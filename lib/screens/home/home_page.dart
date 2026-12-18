import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/screens/auth/login_page.dart';
import 'package:aera/screens/chat/chat_page.dart';
import 'package:aera/screens/chat/chatbot_page.dart';
import 'package:aera/screens/chat/group_chat_page.dart';
import 'package:aera/screens/contacts/add_contact_page.dart';
import 'package:aera/screens/home/widgets/contact_tile.dart';
import 'package:aera/screens/home/widgets/home_drawer.dart';
import 'package:aera/screens/settings/about_developer_page.dart';
import 'package:aera/screens/settings/settings_page.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:lottie/lottie.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

class MyHomePage extends StatefulWidget {
  final VoidCallback toggleTheme;

  const MyHomePage({super.key, required this.toggleTheme});

  @override
  State<MyHomePage> createState() => _MyHomePageState();
}

class _MyHomePageState extends State<MyHomePage> with WidgetsBindingObserver {
  RealtimeChannel? _presenceChannel;
  RealtimeChannel? _contactChannel;
  final TextEditingController _searchController = TextEditingController();
  bool _showSearch = false;
  String _searchQuery = '';
  int _filterIndex = 0; // 0: All, 1: Unread, 2: Groups

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);

    if (!AuthService.instance.isLoggedIn) {
      Future.microtask(() {
        if (!mounted) return;
        Navigator.pushReplacement(
          context,
          MaterialPageRoute(
            builder: (_) => LoginPage(toggleTheme: widget.toggleTheme),
          ),
        );
      });
      return;
    }

    _initializeHome();
  }

  Future<void> _initializeHome() async {
    chatApi.fetchApiKeys();
    chatApi.saveFcmToken();
    chatApi.subscribeGroups();
    chatApi.setOnline();

    await Future.wait([
      refreshContacts(),
      refreshAllChats(),
    ]);
    await _fetchOnlineContacts();
    _subscribeRealtime();
  }

  Future<void> refreshContacts() async {
    final email = AuthService.instance.currentEmail;
    if (email == null) return;
    final prevCount =
        (AppState.instance.contacts.value['contacts'] as List?)?.length ?? 0;
    final data = await chatApi.getUserContacts(email);
    AppState.instance.updateContacts(data);
    final newCount = (data['contacts'] as List?)?.length ?? 0;
    if (newCount != prevCount) {
      _subscribeRealtime();
    }
  }

  Future<void> refreshAllChats() async {
    final email = AuthService.instance.currentEmail;
    if (email == null) return;
    final chats = await chatApi.getAllChatsFormatted(email);
    AppState.instance.mergeAllChats(chats);
  }

  Future<void> _fetchOnlineContacts() async {
    final online = await chatApi.getOnlineContacts();
    AppState.instance.onlineUsers.value = online;
  }

  void _subscribeRealtime() {
    final contacts = AppState.instance.contacts.value['contacts'];
    if (contacts is! List) return;

    final ids = contacts
        .map((c) => c is Map ? c['id'] : null)
        .where((id) => id != null && id.toString().isNotEmpty)
        .toList();

    if (ids.isNotEmpty) {
      _presenceChannel?.unsubscribe();
      _presenceChannel = Supabase.instance.client
          .channel('presence_subset')
          .onPostgresChanges(
            event: PostgresChangeEvent.all,
            schema: 'public',
            table: 'user_presence',
            filter: PostgresChangeFilter(
              type: PostgresChangeFilterType.inFilter,
              column: 'user_id',
              value: ids,
            ),
            callback: (payload) {
              final data = payload.newRecord;
              final userId = data['user_id']?.toString();
              if (userId == null) return;
              final updated = Map<String, bool>.from(
                AppState.instance.onlineUsers.value,
              );
              updated[userId] = SupabaseChatApi.isPresenceActive(data);
              AppState.instance.onlineUsers.value = updated;
            },
          )
          .subscribe();
    }

    final chatIds = contacts
        .map((c) => c is Map ? c['chat_id'] : null)
        .where((id) => id != null && id.toString().isNotEmpty)
        .toList();

    if (chatIds.isNotEmpty) {
      _contactChannel?.unsubscribe();
      _contactChannel = Supabase.instance.client
          .channel('last_message')
          .onPostgresChanges(
            event: PostgresChangeEvent.all,
            schema: 'public',
            table: 'user_contacts',
            filter: PostgresChangeFilter(
              type: PostgresChangeFilterType.inFilter,
              column: 'chat_id',
              value: chatIds,
            ),
            callback: (payload) async {
              await refreshContacts();
              final changedChatId = payload.newRecord['chat_id']?.toString();
              if (changedChatId != null && changedChatId.isNotEmpty) {
                final lastTs = AppState.instance.getLastTimestamp(changedChatId);
                await chatApi.syncNewMessages(
                  changedChatId,
                  afterTimestamp: lastTs,
                );
              }
            },
          )
          .subscribe();
    }
  }

  Future<void> _onRefresh() async {
    await SyncQueueService.instance.flushQueue();
    await Future.wait([
      refreshContacts(),
      refreshAllChats(),
    ]);
    await _fetchOnlineContacts();
  }

  Future<void> _clearContactChat(Map<String, dynamic> contact) async {
    final chatId = contact['chat_id']?.toString();
    if (chatId == null || chatId.isEmpty) return;
    await SyncQueueService.instance.enqueueClearChat(chatId: chatId);
  }

  Future<void> _deleteContact(Map<String, dynamic> contact) async {
    final email = AuthService.instance.currentEmail;
    if (email == null) return;
    final chatId = contact['chat_id']?.toString() ?? '';

    if (contact['group'] == true) {
      await SyncQueueService.instance.enqueueLeaveGroup(
        myEmail: email,
        chatId: chatId,
      );
    } else {
      await SyncQueueService.instance.enqueueRemoveContact(
        myEmail: email,
        contactId: contact['id'].toString(),
        chatId: chatId,
      );
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) {
      chatApi.setOnline();
    } else if (state == AppLifecycleState.paused ||
        state == AppLifecycleState.detached ||
        state == AppLifecycleState.inactive) {
      chatApi.setOffline();
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _presenceChannel?.unsubscribe();
    _contactChannel?.unsubscribe();
    _searchController.dispose();
    chatApi.setOffline();
    super.dispose();
  }

  void _showAboutAeraSheet() {
    HapticFeedback.lightImpact();
    final c = AppThemeColors.of(context);
    final accent = c.isDark ? kPendingBubbleColor : kPrimaryVariant;

    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: c.surface,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(24)),
      ),
      builder: (sheetCtx) => SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(20, 12, 20, 22),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Container(
                width: 38,
                height: 4,
                decoration: BoxDecoration(
                  color: c.border,
                  borderRadius: BorderRadius.circular(2),
                ),
              ),
              const SizedBox(height: 18),
              Text(
                'Aera',
                style: GoogleFonts.moiraiOne(
                  fontSize: 42,
                  letterSpacing: 8,
                  color: c.textPrimary,
                  fontWeight: FontWeight.w500,
                ),
              ),
              const SizedBox(height: 4),
              Text(
                'Across Space 🚀 & Time · v1.0.0',
                style: GoogleFonts.exo2(
                  fontSize: 12.5,
                  color: c.textSecondary,
                ),
              ),
              const SizedBox(height: 16),
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(14),
                decoration: BoxDecoration(
                  color: c.inputBg,
                  borderRadius: BorderRadius.circular(16),
                  border: Border.all(color: c.border),
                ),
                child: Column(
                  children: [
                    _AboutFeatureRow(
                      icon: Icons.bolt_rounded,
                      color: accent,
                      text:
                          'Real-time chats, groups & instant offline queue sync',
                    ),
                    const SizedBox(height: 8),
                    _AboutFeatureRow(
                      icon: Icons.auto_awesome_outlined,
                      color: accent,
                      text: 'Aurex AI assistant built right into your chats',
                    ),
                    const SizedBox(height: 8),
                    _AboutFeatureRow(
                      icon: Icons.lock_outline_rounded,
                      color: accent,
                      text:
                          'Custom privacy controls, read receipts & media sharing',
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 14),
              Material(
                color: c.inputBg,
                borderRadius: BorderRadius.circular(16),
                clipBehavior: Clip.antiAlias,
                child: InkWell(
                  onTap: () {
                    Navigator.pop(sheetCtx);
                    Navigator.push(
                      context,
                      MaterialPageRoute(
                        builder: (_) => const AboutDeveloperPage(),
                      ),
                    );
                  },
                  child: Container(
                    padding: const EdgeInsets.all(12),
                    decoration: BoxDecoration(
                      borderRadius: BorderRadius.circular(16),
                      border: Border.all(color: c.border),
                    ),
                    child: Row(
                      children: [
                        ClipRRect(
                          borderRadius: BorderRadius.circular(12),
                          child: Image.asset(
                            'assets/images/Onkar_Proff.png',
                            width: 44,
                            height: 44,
                            fit: BoxFit.cover,
                            errorBuilder: (_, __, ___) => Icon(
                              Icons.person_rounded,
                              size: 32,
                              color: c.textSecondary,
                            ),
                          ),
                        ),
                        const SizedBox(width: 12),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                'Built by Onkar Gaikwad',
                                style: GoogleFonts.josefinSans(
                                  fontSize: 14.5,
                                  fontWeight: FontWeight.w600,
                                  color: c.textPrimary,
                                ),
                              ),
                              Text(
                                'IIT Gandhinagar · Tap to view developer info',
                                style: GoogleFonts.josefinSans(
                                  fontSize: 12,
                                  color: c.textSecondary,
                                ),
                              ),
                            ],
                          ),
                        ),
                        Icon(
                          Icons.chevron_right_rounded,
                          color: c.textSecondary,
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  bool _isChatUnread(Map<String, dynamic> contact) {
    final userEmail = AuthService.instance.currentEmail;
    if (userEmail == null) return false;
    final chatsMap = AppState.instance.allChats.value['chats'];
    if (chatsMap is! Map) return false;
    final chatObj = chatsMap[contact['chat_id']];
    if (chatObj is! Map) return false;
    final messages = chatObj['messages'];
    if (messages is! List || messages.isEmpty) return false;
    final lastMsg = messages.last;
    if (lastMsg is! Map) return false;
    final seenMap = MessageParser.decodeSeenMap(lastMsg['msg_seen']);
    return seenMap.containsKey(userEmail) && seenMap[userEmail] == false;
  }

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    final photoUrl = AuthService.instance.currentPhotoUrl;

    return Scaffold(
      drawerEnableOpenDragGesture: false,
      drawerEdgeDragWidth: 200,
      drawer: HomeDrawer(toggleTheme: widget.toggleTheme),
      floatingActionButton: FloatingActionButton(
        heroTag: 'home_add_fab',
        elevation: 4,
        backgroundColor: isDark ? kSentMessage : kPrimaryVariant,
        foregroundColor: Colors.white,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(16),
        ),
        onPressed: () {
          HapticFeedback.selectionClick();
          Navigator.push(
            context,
            MaterialPageRoute(builder: (_) => const AddContactPage()),
          );
        },
        child: const Icon(Icons.person_add_alt_1_rounded, size: 23),
      ),
      appBar: AppBar(
        leading: Center(
          child: Tooltip(
            message: _showSearch ? 'Close' : 'Search & filter',
            child: Material(
              color: Colors.white.withValues(alpha: _showSearch ? 0.22 : 0.12),
              borderRadius: BorderRadius.circular(11),
              clipBehavior: Clip.antiAlias,
              child: InkWell(
                borderRadius: BorderRadius.circular(11),
                onTap: () {
                  HapticFeedback.selectionClick();
                  setState(() {
                    _showSearch = !_showSearch;
                    if (!_showSearch) {
                      _searchController.clear();
                      _searchQuery = '';
                      _filterIndex = 0;
                    }
                  });
                },
                child: SizedBox(
                  width: 38,
                  height: 38,
                  child: AnimatedSwitcher(
                    duration: const Duration(milliseconds: 200),
                    switchInCurve: Curves.easeOutCubic,
                    switchOutCurve: Curves.easeInCubic,
                    transitionBuilder: (child, anim) => FadeTransition(
                      opacity: anim,
                      child: ScaleTransition(scale: anim, child: child),
                    ),
                    child: Icon(
                      _showSearch
                          ? Icons.close_rounded
                          : Icons.manage_search_rounded,
                      key: ValueKey(_showSearch),
                      size: 22,
                      color: Colors.white,
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
        backgroundColor: isDark ? kSentMessage : kTextHint,
        foregroundColor: Colors.white,
        centerTitle: true,
        elevation: 0,
        scrolledUnderElevation: 0,
        bottom: appBarDivider(context),
        title: GestureDetector(
          onTap: _showAboutAeraSheet,
          child: Text(
            'Aera',
            style: GoogleFonts.moiraiOne(
              letterSpacing: 6,
              fontSize: 27,
              fontWeight: FontWeight.w500,
            ),
          ),
        ),
        actions: [
          IconButton(
            tooltip: 'Aurex AI',
            onPressed: () {
              HapticFeedback.selectionClick();
              Navigator.push(
                context,
                MaterialPageRoute(builder: (_) => const ChatbotPage()),
              );
            },
            icon: Image.asset(
              'assets/images/ai.png',
              width: 24,
              height: 24,
              color: Colors.white,
            ),
          ),
          const SizedBox(width: 4),
          GestureDetector(
            onTap: () {
              HapticFeedback.lightImpact();
              Navigator.push(
                context,
                MaterialPageRoute(
                  builder: (_) => SettingsPage(toggleTheme: widget.toggleTheme),
                ),
              );
            },
            child: Padding(
              padding: const EdgeInsets.only(right: 12),
              child: UserAvatar(
                imageUrl: photoUrl,
                size: 38,
                borderRadius: 12,
              ),
            ),
          ),
        ],
      ),
      body: ValueListenableBuilder<Map<String, dynamic>>(
        valueListenable: AppState.instance.contacts,
        builder: (_, contactsData, _) {
          final count = contactsData['contact_count'] as int?;
          final list = contactsData['contacts'];

          return RefreshIndicator(
            elevation: 10,
            color: kAccentVariant,
            onRefresh: _onRefresh,
            child: AnimatedSwitcher(
              duration: const Duration(milliseconds: 220),
              switchInCurve: Curves.easeOutCubic,
              child: count == null
                  ? ListView(
                      key: const ValueKey('home_loading'),
                      physics: const BouncingScrollPhysics(
                        parent: AlwaysScrollableScrollPhysics(),
                      ),
                      children: [
                        const SizedBox(height: 260),
                        Center(
                          child: Lottie.asset(
                            'assets/lotties/Sandy_Loading.json',
                          ),
                        ),
                      ],
                    )
                  : (count == 0 || list is! List || list.isEmpty)
                      ? ListView(
                          key: const ValueKey('home_empty'),
                          physics: const BouncingScrollPhysics(
                            parent: AlwaysScrollableScrollPhysics(),
                          ),
                        children: [
                          const SizedBox(height: 180),
                          Center(
                            child: Column(
                              children: [
                                Icon(
                                  Icons.chat_bubble_outline_rounded,
                                  size: 48,
                                  color: AppThemeColors.of(context)
                                      .textSecondary
                                      .withValues(alpha: 0.7),
                                ),
                                const SizedBox(height: 14),
                                Text(
                                  'No conversations yet',
                                  style: GoogleFonts.josefinSans(
                                    fontSize: 17,
                                    fontWeight: FontWeight.w600,
                                    color:
                                        AppThemeColors.of(context).textPrimary,
                                  ),
                                ),
                                const SizedBox(height: 6),
                                Text(
                                  'Tap + below to add a contact or create a group',
                                  style: GoogleFonts.josefinSans(
                                    fontSize: 13,
                                    color: AppThemeColors.of(context)
                                        .textSecondary,
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ],
                      )
                    : ValueListenableBuilder<Map<String, bool>>(
                        valueListenable: AppState.instance.onlineUsers,
                        builder: (_, onlineMap, _) {
                          return ValueListenableBuilder<Set<String>>(
                            valueListenable: AppState.instance.pinnedChatIds,
                            builder: (_, pinnedIds, _) {
                              final c = AppThemeColors.of(context);
                              final items = list
                                  .whereType<Map>()
                                  .map((e) => Map<String, dynamic>.from(e))
                                  .where((contact) {
                                    if (_filterIndex == 1 &&
                                        !_isChatUnread(contact)) {
                                      return false;
                                    }
                                    if (_filterIndex == 2 &&
                                        contact['group'] != true) {
                                      return false;
                                    }
                                    if (_searchQuery.isNotEmpty) {
                                      final name =
                                          (contact['name']?.toString() ?? '')
                                              .toLowerCase();
                                      if (!name.contains(_searchQuery)) {
                                        return false;
                                      }
                                    }
                                    return true;
                                  })
                                  .toList();

                              items.sort((a, b) {
                                final aPinned = pinnedIds.contains(
                                  a['chat_id']?.toString() ?? '',
                                );
                                final bPinned = pinnedIds.contains(
                                  b['chat_id']?.toString() ?? '',
                                );
                                if (aPinned == bPinned) return 0;
                                return aPinned ? -1 : 1;
                              });

                              return Column(
                                children: [
                                  AnimatedSize(
                                    duration: const Duration(milliseconds: 220),
                                    curve: Curves.easeOutCubic,
                                    alignment: Alignment.topCenter,
                                    child: AnimatedSwitcher(
                                      duration: const Duration(
                                        milliseconds: 180,
                                      ),
                                      switchInCurve: Curves.easeOutCubic,
                                      switchOutCurve: Curves.easeInCubic,
                                      transitionBuilder: (child, anim) =>
                                          FadeTransition(
                                        opacity: anim,
                                        child: SlideTransition(
                                          position: Tween<Offset>(
                                            begin: const Offset(0, -0.08),
                                            end: Offset.zero,
                                          ).animate(anim),
                                          child: child,
                                        ),
                                      ),
                                      child: _showSearch
                                        ? Padding(
                                            key: const ValueKey('home_search'),
                                            padding: const EdgeInsets.fromLTRB(
                                              8,
                                              8,
                                              8,
                                              4,
                                            ),
                                            child: Column(
                                              children: [
                                                SizedBox(
                                                  height: 42,
                                                  child: TextField(
                                                    controller:
                                                        _searchController,
                                                    autofocus: true,
                                                    onChanged: (v) => setState(
                                                      () => _searchQuery = v
                                                          .trim()
                                                          .toLowerCase(),
                                                    ),
                                                    cursorColor: c.textPrimary,
                                                    style:
                                                        GoogleFonts.josefinSans(
                                                      color: c.textPrimary,
                                                      fontSize: 14,
                                                    ),
                                                    decoration: InputDecoration(
                                                      isDense: true,
                                                      contentPadding:
                                                          const EdgeInsets
                                                              .symmetric(
                                                        vertical: 10,
                                                      ),
                                                      prefixIcon: Icon(
                                                        Icons.search_rounded,
                                                        size: 19,
                                                        color: c.textSecondary,
                                                      ),
                                                      suffixIcon: _searchQuery
                                                              .isNotEmpty
                                                          ? IconButton(
                                                              icon: Icon(
                                                                Icons
                                                                    .close_rounded,
                                                                size: 17,
                                                                color: c
                                                                    .textSecondary,
                                                              ),
                                                              onPressed: () {
                                                                _searchController
                                                                    .clear();
                                                                setState(
                                                                  () =>
                                                                      _searchQuery =
                                                                          '',
                                                                );
                                                              },
                                                            )
                                                          : null,
                                                      hintText:
                                                          'Search chats...',
                                                      hintStyle: GoogleFonts
                                                          .josefinSans(
                                                        color: c.textSecondary,
                                                        fontSize: 13.5,
                                                      ),
                                                      filled: true,
                                                      fillColor: c.surface,
                                                      enabledBorder:
                                                          OutlineInputBorder(
                                                        borderRadius:
                                                            BorderRadius
                                                                .circular(14),
                                                        borderSide: BorderSide(
                                                          color: c.border,
                                                        ),
                                                      ),
                                                      focusedBorder:
                                                          OutlineInputBorder(
                                                        borderRadius:
                                                            BorderRadius
                                                                .circular(14),
                                                        borderSide:
                                                            const BorderSide(
                                                          color:
                                                              kPrimaryVariant,
                                                          width: 1.3,
                                                        ),
                                                      ),
                                                    ),
                                                  ),
                                                ),
                                                const SizedBox(height: 6),
                                                Row(
                                                  children: [
                                                    for (final entry
                                                        in const [
                                                      (0, 'All'),
                                                      (1, 'Unread'),
                                                      (2, 'Groups'),
                                                    ])
                                                      Padding(
                                                        padding:
                                                            const EdgeInsets
                                                                .only(
                                                          right: 8,
                                                        ),
                                                        child: ChoiceChip(
                                                          visualDensity:
                                                              VisualDensity
                                                                  .compact,
                                                          label: Text(
                                                            entry.$2,
                                                            style: GoogleFonts
                                                                .josefinSans(
                                                              fontSize: 12,
                                                              fontWeight:
                                                                  FontWeight
                                                                      .w500,
                                                              color: _filterIndex ==
                                                                      entry.$1
                                                                  ? Colors.white
                                                                  : c.textSecondary,
                                                            ),
                                                          ),
                                                          selected:
                                                              _filterIndex ==
                                                                  entry.$1,
                                                          selectedColor:
                                                              kPrimaryVariant,
                                                          backgroundColor:
                                                              c.surface,
                                                          side: BorderSide(
                                                            color:
                                                                _filterIndex ==
                                                                        entry.$1
                                                                    ? kPrimaryVariant
                                                                    : c.border,
                                                          ),
                                                          shape:
                                                              RoundedRectangleBorder(
                                                            borderRadius:
                                                                BorderRadius
                                                                    .circular(
                                                              18,
                                                            ),
                                                          ),
                                                          onSelected: (_) =>
                                                              setState(
                                                            () => _filterIndex =
                                                                entry.$1,
                                                          ),
                                                        ),
                                                      ),
                                                  ],
                                                ),
                                              ],
                                            ),
                                          )
                                        : const SizedBox.shrink(
                                            key: ValueKey('home_search_empty'),
                                          ),
                                    ),
                                  ),
                                  Expanded(
                                    child: items.isEmpty
                                        ? ListView(
                                            physics:
                                                const BouncingScrollPhysics(
                                              parent:
                                                  AlwaysScrollableScrollPhysics(),
                                            ),
                                            children: [
                                              const SizedBox(height: 120),
                                              Center(
                                                child: Text(
                                                  'No matching chats',
                                                  style:
                                                      GoogleFonts.josefinSans(
                                                    fontSize: 15,
                                                    color: c.textSecondary,
                                                  ),
                                                ),
                                              ),
                                            ],
                                          )
                                        : ListView.builder(
                                            padding: const EdgeInsets.only(
                                              top: 4,
                                              bottom: 84,
                                            ),
                                            physics:
                                                const BouncingScrollPhysics(
                                              parent:
                                                  AlwaysScrollableScrollPhysics(),
                                            ),
                                            itemCount: items.length,
                                            itemBuilder: (_, index) {
                                              final contact = items[index];
                                              final isOnline = onlineMap[
                                                      contact['id']
                                                          ?.toString()] ??
                                                  false;
                                              return ContactTile(
                                                contact: contact,
                                                isOnline: isOnline,
                                                onClearChat: () =>
                                                    _clearContactChat(contact),
                                                onDelete: () =>
                                                    _deleteContact(contact),
                                                onTap: () {
                                                  Navigator.push(
                                                    context,
                                                    MaterialPageRoute(
                                                      builder: (_) => contact[
                                                                  'group'] ==
                                                              true
                                                          ? GroupChatPage(
                                                              chatId: contact[
                                                                      'chat_id']
                                                                  .toString(),
                                                            )
                                                          : ChatPage(
                                                              contactId:
                                                                  contact['id']
                                                                      .toString(),
                                                            ),
                                                    ),
                                                  );
                                                },
                                              );
                                            },
                                          ),
                                  ),
                                ],
                              );
                            },
                          );
                        },
                      ),
            ),
          );
        },
      ),
    );
  }
}

class _AboutFeatureRow extends StatelessWidget {
  final IconData icon;
  final Color color;
  final String text;

  const _AboutFeatureRow({
    required this.icon,
    required this.color,
    required this.text,
  });

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return Row(
      children: [
        Icon(icon, size: 17, color: color),
        const SizedBox(width: 10),
        Expanded(
          child: Text(
            text,
            style: GoogleFonts.josefinSans(
              fontSize: 13,
              color: c.textPrimary,
            ),
          ),
        ),
      ],
    );
  }
}
