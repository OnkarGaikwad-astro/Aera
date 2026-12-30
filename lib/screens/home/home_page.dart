import 'dart:async';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/ai_service.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/call_service.dart';
import 'package:aera/core/services/notes_service.dart';
import 'package:aera/core/services/share_intent_service.dart';
import 'package:aera/core/services/snaps_service.dart';
import 'package:aera/core/services/stories_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/screens/auth/login_page.dart';
import 'package:aera/screens/chat/chat_page.dart';
import 'package:aera/screens/chat/chatbot_page.dart';
import 'package:aera/screens/chat/group_chat_page.dart';
import 'package:aera/screens/contacts/add_contact_page.dart';
import 'package:aera/screens/home/tabs/notes_stories_page.dart';
import 'package:aera/screens/home/tabs/snaps_page.dart';
import 'package:aera/screens/home/widgets/contact_tile.dart';
import 'package:aera/screens/home/widgets/home_drawer.dart';
import 'package:aera/screens/settings/about_developer_page.dart';
import 'package:aera/screens/settings/settings_page.dart';
import 'package:aera/widgets/common/network_status_strip.dart';
import 'package:aera/widgets/common/wallpaper_background.dart';
import 'package:aera/widgets/home/aera_notes_strip.dart';
import 'package:aera/widgets/local_image_preview.dart';
import 'package:aera/widgets/snapchat_refresh.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/cupertino.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:image_picker/image_picker.dart';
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
  RealtimeChannel? _typingChannel;
  final TextEditingController _searchController = TextEditingController();
  bool _showSearch = false;
  bool _isRefreshing = false;
  String _searchQuery = '';
  Timer? _semanticDebounce;
  bool _semanticLoading = false;
  bool _semanticSearched = false;
  List<Map<String, dynamic>> _semanticResults = const [];
  int _filterIndex = 0; // 0: All, 1: Unread, 2: Groups
  int _tabIndex = 0; // 0: Chats, 1: Snaps, 2: Notes & Stories
  Map<String, dynamic>? _selectedWebContact;
  bool _selectedWebChatbot = false;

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
    NotesService.instance.subscribe();
    SnapsService.instance.subscribe();
    StoriesService.instance.subscribe();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      final mq = MediaQuery.of(context);
      final decodeW =
          (mq.size.width * mq.devicePixelRatio).round().clamp(480, 1440);
      precacheImage(
        ResizeImage(
          const AssetImage('assets/images/planet.jpg'),
          width: decodeW,
        ),
        context,
      );
    });
    ShareIntentService.instance.sharedImages.addListener(_onSharedImages);
    if (ShareIntentService.instance.sharedImages.value.isNotEmpty) {
      WidgetsBinding.instance.addPostFrameCallback((_) => _onSharedImages());
    }
  }

  Future<void> _initializeHome() async {
    chatApi.fetchApiKeys();
    chatApi.saveFcmToken();
    chatApi.subscribeGroups();
    chatApi.setOnline();
    CallService.instance.startListeningForIncomingCalls();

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

      _typingChannel?.unsubscribe();
      _typingChannel = Supabase.instance.client
          .channel('home_typing_status')
          .onPostgresChanges(
            event: PostgresChangeEvent.all,
            schema: 'public',
            table: 'typing_status',
            filter: PostgresChangeFilter(
              type: PostgresChangeFilterType.inFilter,
              column: 'chat_id',
              value: chatIds,
            ),
            callback: (payload) {
              final data = payload.newRecord;
              final chatId = data['chat_id']?.toString() ?? '';
              final uid = data['user_id']?.toString() ?? '';
              if (chatId.isEmpty || uid == AuthService.instance.currentEmail) {
                return;
              }
              AppState.instance.setChatTyping(
                chatId,
                data['is_typing'] == true ? uid : null,
              );
            },
          )
          .subscribe();
    }
  }

  Future<void> _onRefresh() async {
    if (_isRefreshing) return;
    if (AppState.instance.hapticsEnabled.value) {
      HapticFeedback.mediumImpact();
    }
    if (mounted) setState(() => _isRefreshing = true);
    try {
      await Future.wait([
        SyncQueueService.instance.flushQueue(),
        refreshContacts(),
        refreshAllChats(),
        _fetchOnlineContacts(),
      ]).timeout(const Duration(seconds: 12));
    } catch (_) {
    } finally {
      if (mounted) {
        setState(() => _isRefreshing = false);
        if (AppState.instance.hapticsEnabled.value) {
          HapticFeedback.heavyImpact();
        }
      }
    }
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
    ShareIntentService.instance.sharedImages.removeListener(_onSharedImages);
    WidgetsBinding.instance.removeObserver(this);
    _presenceChannel?.unsubscribe();
    _contactChannel?.unsubscribe();
    _typingChannel?.unsubscribe();
    _semanticDebounce?.cancel();
    _searchController.dispose();
    chatApi.setOffline();
    super.dispose();
  }

  void _scheduleSemanticSearch(String query) {
    _semanticDebounce?.cancel();
    final q = query.trim();
    if (_filterIndex != 3 || q.isEmpty) {
      if (_semanticResults.isNotEmpty || _semanticLoading || _semanticSearched) {
        setState(() {
          _semanticResults = const [];
          _semanticLoading = false;
          _semanticSearched = false;
        });
      }
      return;
    }
    _semanticDebounce = Timer(
      const Duration(milliseconds: 450),
      () => _runHomeSemanticSearch(q),
    );
  }

  Future<void> _runHomeSemanticSearch(String query) async {
    if (!AppState.instance.semanticSearchEnabled.value) {
      setState(() {
        _semanticResults = const [];
        _semanticLoading = false;
        _semanticSearched = true;
      });
      return;
    }
    final contactsMap = AppState.instance.contacts.value;
    final rawList = (contactsMap['contacts'] as List?) ?? const [];
    final chatEntries = <({String chatId, Map<String, dynamic> contact})>[];
    final seen = <String>{};
    for (final raw in rawList.take(15)) {
      if (raw is! Map) continue;
      final m = Map<String, dynamic>.from(raw);
      final cid = m['chat_id']?.toString() ?? '';
      if (cid.isEmpty || !seen.add(cid)) continue;
      chatEntries.add((chatId: cid, contact: m));
    }
    if (chatEntries.isEmpty) return;

    setState(() {
      _semanticLoading = true;
      _semanticSearched = true;
    });

    final batches = await Future.wait(
      chatEntries.map((entry) async {
        final hits = await AiService.instance.semanticSearch(
          chatId: entry.chatId,
          query: query,
          limit: 4,
        );
        return hits
            .map((h) => {
                  ...h,
                  '_contact': entry.contact,
                  '_chat_id': entry.chatId,
                })
            .toList();
      }),
    );

    final merged = <Map<String, dynamic>>[];
    for (final b in batches) {
      merged.addAll(b);
    }
    merged.sort((a, b) {
      final sa = (a['similarity'] as num?)?.toDouble() ?? 0.0;
      final sb = (b['similarity'] as num?)?.toDouble() ?? 0.0;
      return sb.compareTo(sa);
    });

    if (!mounted) return;
    setState(() {
      _semanticResults = merged.take(20).toList();
      _semanticLoading = false;
    });
  }

  Widget _buildHomeSemanticResults(AppThemeColors c) {
    if (!AppState.instance.semanticSearchEnabled.value) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 28),
          child: Text(
            'Semantic search is turned off in Settings → Semantic Search.',
            textAlign: TextAlign.center,
            style: GoogleFonts.josefinSans(
              fontSize: 14,
              color: c.textSecondary,
            ),
          ),
        ),
      );
    }
    if (_semanticLoading) {
      return const Center(child: CircularProgressIndicator(strokeWidth: 2));
    }
    if (!_semanticSearched || _searchQuery.isEmpty) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 28),
          child: Text(
            'Type a meaning or idea to search messages across your chats.',
            textAlign: TextAlign.center,
            style: GoogleFonts.josefinSans(
              fontSize: 14,
              color: c.textSecondary,
            ),
          ),
        ),
      );
    }
    if (_semanticResults.isEmpty) {
      return Center(
        child: Text(
          'No matching messages found',
          style: GoogleFonts.josefinSans(
            fontSize: 14.5,
            color: c.textSecondary,
          ),
        ),
      );
    }
    return ListView.separated(
      padding: const EdgeInsets.fromLTRB(12, 4, 12, 84),
      itemCount: _semanticResults.length,
      separatorBuilder: (_, _) => Divider(height: 1, color: c.divider),
      itemBuilder: (_, i) {
        final r = _semanticResults[i];
        final contact = Map<String, dynamic>.from(
          (r['_contact'] as Map?) ?? const {},
        );
        final chatId = r['_chat_id']?.toString() ?? '';
        final isGroup = contact['group'] == true;
        final chatName = contact['name']?.toString() ?? 'Chat';
        final avatar = contact['profile_pic']?.toString() ?? '';
        final preview = MessageParser.formatLastMessagePreview(
          r['msg']?.toString() ?? '',
          type: r['type']?.toString(),
        );
        final sim = ((r['similarity'] as num?)?.toDouble() ?? 0.0) * 100;

        return ListTile(
          contentPadding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
          leading: UserAvatar(imageUrl: avatar, size: 42, borderRadius: 12),
          title: Row(
            children: [
              Expanded(
                child: Text(
                  chatName,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.josefinSans(
                    fontWeight: FontWeight.w600,
                    color: c.textPrimary,
                  ),
                ),
              ),
              if (sim > 0)
                Text(
                  '${sim.round()}%',
                  style: GoogleFonts.exo2(
                    fontSize: 11,
                    fontWeight: FontWeight.w600,
                    color: kAccent,
                  ),
                ),
            ],
          ),
          subtitle: Text(
            preview,
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: GoogleFonts.exo2(
              fontSize: 12.5,
              color: c.textSecondary,
            ),
          ),
          onTap: () {
            if (isGroup) {
              Navigator.push(
                context,
                MaterialPageRoute(
                  builder: (_) => GroupChatPage(chatId: chatId),
                ),
              );
            } else {
              final peerId = (contact['id'] ?? contact['user_id'])?.toString() ?? '';
              if (peerId.isEmpty) return;
              Navigator.push(
                context,
                MaterialPageRoute(
                  builder: (_) => ChatPage(contactId: peerId),
                ),
              );
            }
          },
        );
      },
    );
  }

  Widget _buildOnlineNowStrip(
    BuildContext context,
    List<Map<String, dynamic>> onlineFriends, {
    required bool isWideWeb,
  }) {
    final c = AppThemeColors.of(context);
    return Container(
      height: 82,
      width: double.infinity,
      padding: const EdgeInsets.only(top: 10, bottom: 4),
      child: ListView.separated(
        scrollDirection: Axis.horizontal,
        physics: const BouncingScrollPhysics(),
        padding: const EdgeInsets.symmetric(horizontal: 14),
        itemCount: onlineFriends.length,
        separatorBuilder: (_, _) => const SizedBox(width: 14),
        itemBuilder: (_, idx) {
          final friend = onlineFriends[idx];
          final peerId =
              (friend['id'] ?? friend['user_id'])?.toString() ?? '';
          final fullName = friend['name']?.toString().trim() ?? peerId;
          final firstName = fullName.split(RegExp(r'\s+')).first;
          final pic = friend['profile_pic']?.toString() ?? '';

          return GestureDetector(
            onTap: () {
              HapticFeedback.selectionClick();
              if (peerId.isEmpty) return;
              if (isWideWeb) {
                setState(() {
                  _selectedWebChatbot = false;
                  _selectedWebContact = friend;
                });
                return;
              }
              Navigator.push(
                context,
                MaterialPageRoute(
                  builder: (_) => ChatPage(contactId: peerId),
                ),
              );
            },
            child: SizedBox(
              width: 54,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Stack(
                    clipBehavior: Clip.none,
                    children: [
                      Container(
                        padding: const EdgeInsets.all(2),
                        decoration: BoxDecoration(
                          borderRadius: BorderRadius.circular(15),
                          border: Border.all(
                            color: const Color(0xFF4ADE80)
                                .withValues(alpha: 0.72),
                            width: 1.5,
                          ),
                        ),
                        child: UserAvatar(
                          imageUrl: pic,
                          size: 42,
                          borderRadius: 12,
                        ),
                      ),
                      Positioned(
                        right: -1,
                        bottom: -1,
                        child: Container(
                          width: 11,
                          height: 11,
                          decoration: BoxDecoration(
                            color: const Color(0xFF22C55E),
                            shape: BoxShape.circle,
                            border: Border.all(
                              color: c.isDark
                                  ? const Color(0xFF0B1324)
                                  : Colors.white,
                              width: 1.8,
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 5),
                  Text(
                    firstName,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 10.5,
                      fontWeight: FontWeight.w500,
                      color: Colors.white.withValues(alpha: 0.9),
                    ),
                  ),
                ],
              ),
            ),
          );
        },
      ),
    );
  }

  void _onSharedImages() {
    if (!mounted) return;
    final files = ShareIntentService.instance.consumeSharedImages();
    if (files.isEmpty) return;
    _showShareTargetSheet(files);
  }

  void _showShareTargetSheet(List<XFile> files) {
    final c = AppThemeColors.of(context);
    final rawList = AppState.instance.contacts.value['contacts'] as List? ?? [];
    final targets = rawList
        .whereType<Map>()
        .map((e) => Map<String, dynamic>.from(e))
        .toList();

    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: c.surface,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(24)),
      ),
      builder: (sheetCtx) {
        final maxHeight = MediaQuery.of(sheetCtx).size.height * 0.72;
        return SafeArea(
          child: ConstrainedBox(
            constraints: BoxConstraints(maxHeight: maxHeight),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const SizedBox(height: 10),
                Container(
                  width: 38,
                  height: 4,
                  decoration: BoxDecoration(
                    color: c.border,
                    borderRadius: BorderRadius.circular(2),
                  ),
                ),
                Padding(
                  padding: const EdgeInsets.fromLTRB(20, 14, 20, 10),
                  child: Row(
                    children: [
                      Text(
                        'Send to...',
                        style: GoogleFonts.josefinSans(
                          fontSize: 19,
                          fontWeight: FontWeight.w700,
                          color: c.textPrimary,
                        ),
                      ),
                      const Spacer(),
                      Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 10,
                          vertical: 4,
                        ),
                        decoration: BoxDecoration(
                          color: c.isDark
                              ? kPendingBubbleColor.withValues(alpha: 0.2)
                              : kPrimaryVariant.withValues(alpha: 0.12),
                          borderRadius: BorderRadius.circular(12),
                        ),
                        child: Text(
                          '${files.length} ${files.length == 1 ? 'photo' : 'photos'}',
                          style: GoogleFonts.josefinSans(
                            fontSize: 12,
                            fontWeight: FontWeight.w600,
                            color: c.isDark
                                ? kPendingBubbleColor
                                : kPrimaryVariant,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
                SizedBox(
                  height: 60,
                  child: ListView.separated(
                    scrollDirection: Axis.horizontal,
                    padding: const EdgeInsets.symmetric(horizontal: 20),
                    itemCount: files.length,
                    separatorBuilder: (_, __) => const SizedBox(width: 8),
                    itemBuilder: (_, idx) => ClipRRect(
                      borderRadius: BorderRadius.circular(10),
                      child: LocalImagePreview(
                        path: files[idx].path,
                        width: 56,
                        height: 56,
                        fit: BoxFit.cover,
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 12),
                Divider(height: 1, color: c.border),
                if (targets.isEmpty)
                  Padding(
                    padding: const EdgeInsets.symmetric(vertical: 36),
                    child: Text(
                      'No chats available yet',
                      style: GoogleFonts.josefinSans(
                        fontSize: 14,
                        color: c.textSecondary,
                      ),
                    ),
                  )
                else
                  Flexible(
                    child: ListView.separated(
                      shrinkWrap: true,
                      padding: const EdgeInsets.symmetric(vertical: 8),
                      itemCount: targets.length + 1,
                      separatorBuilder: (_, __) => Divider(
                        height: 1,
                        indent: 74,
                        endIndent: 20,
                        color: c.border.withValues(alpha: 0.45),
                      ),
                      itemBuilder: (_, index) {
                        if (index == 0) {
                          return ListTile(
                            contentPadding: const EdgeInsets.symmetric(
                              horizontal: 20,
                              vertical: 4,
                            ),
                            leading: Container(
                              width: 42,
                              height: 42,
                              decoration: BoxDecoration(
                                color: c.isDark
                                    ? kPendingBubbleColor.withValues(alpha: 0.16)
                                    : kPrimaryVariant.withValues(alpha: 0.1),
                                borderRadius: BorderRadius.circular(12),
                              ),
                              padding: const EdgeInsets.all(8),
                              child: Image.asset(
                                'assets/images/ai.png',
                                color: c.isDark
                                    ? kPendingBubbleColor
                                    : kPrimaryVariant,
                              ),
                            ),
                            title: Text(
                              'Aurex AI',
                              style: GoogleFonts.josefinSans(
                                fontSize: 15,
                                fontWeight: FontWeight.w600,
                                color: c.textPrimary,
                              ),
                            ),
                            subtitle: Text(
                              'Ask Aurex about this photo',
                              style: GoogleFonts.josefinSans(
                                fontSize: 12,
                                color: c.textSecondary,
                              ),
                            ),
                            trailing: Icon(
                              Icons.arrow_forward_ios_rounded,
                              size: 15,
                              color: c.textSecondary,
                            ),
                            onTap: () {
                              HapticFeedback.selectionClick();
                              Navigator.pop(sheetCtx);
                              Navigator.push(
                                context,
                                MaterialPageRoute(
                                  builder: (_) =>
                                      ChatbotPage(initialImages: files),
                                ),
                              );
                            },
                          );
                        }
                        final contact = targets[index - 1];
                        final isGroup = contact['group'] == true;
                        final name = contact['name']?.toString() ?? 'Unknown';
                        final photo = contact['image']?.toString() ??
                            contact['photoUrl']?.toString() ??
                            contact['avatar']?.toString() ??
                            '';
                        return ListTile(
                          contentPadding: const EdgeInsets.symmetric(
                            horizontal: 20,
                            vertical: 4,
                          ),
                          leading: UserAvatar(
                            imageUrl: photo,
                            size: 42,
                            borderRadius: 12,
                          ),
                          title: Text(
                            name,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: GoogleFonts.josefinSans(
                              fontSize: 15,
                              fontWeight: FontWeight.w600,
                              color: c.textPrimary,
                            ),
                          ),
                          subtitle: isGroup
                              ? Text(
                                  'Group',
                                  style: GoogleFonts.josefinSans(
                                    fontSize: 12,
                                    color: c.textSecondary,
                                  ),
                                )
                              : null,
                          trailing: Icon(
                            Icons.arrow_forward_ios_rounded,
                            size: 15,
                            color: c.textSecondary,
                          ),
                          onTap: () {
                            HapticFeedback.selectionClick();
                            Navigator.pop(sheetCtx);
                            Navigator.push(
                              context,
                              MaterialPageRoute(
                                builder: (_) => isGroup
                                    ? GroupChatPage(
                                        chatId: contact['chat_id'].toString(),
                                        initialImages: files,
                                      )
                                    : ChatPage(
                                        contactId: contact['id'].toString(),
                                        initialImages: files,
                                      ),
                              ),
                            );
                          },
                        );
                      },
                    ),
                  ),
              ],
            ),
          ),
        );
      },
    );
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
                          'Real-time 1-to-1 & group chats with offline sync queue',
                    ),
                    const SizedBox(height: 9),
                    _AboutFeatureRow(
                      icon: Icons.phone_outlined,
                      color: accent,
                      text:
                          'WebRTC voice calling with background alerts & quick replies',
                    ),
                    const SizedBox(height: 9),
                    _AboutFeatureRow(
                      icon: Icons.draw_outlined,
                      color: accent,
                      text:
                          'Live Type & Draw — type & sketch together in real time',
                    ),
                    const SizedBox(height: 9),
                    _AboutFeatureRow(
                      icon: Icons.auto_awesome_outlined,
                      color: accent,
                      text:
                          'Aurex AI assistant, image analysis & semantic vector search',
                    ),
                    const SizedBox(height: 9),
                    _AboutFeatureRow(
                      icon: Icons.timer_outlined,
                      color: accent,
                      text:
                          'Vanish Mode self-destructing messages & scheduled send',
                    ),
                    const SizedBox(height: 9),
                    _AboutFeatureRow(
                      icon: Icons.wallpaper_rounded,
                      color: accent,
                      text:
                          'Custom per-chat, Home & Live Type wallpapers + dark/light themes',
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
    final isWideWeb = kIsWeb && MediaQuery.sizeOf(context).width >= 820;

    final homeScaffold = Scaffold(
      drawerEnableOpenDragGesture: false,
      drawerEdgeDragWidth: 200,
      drawer: HomeDrawer(toggleTheme: widget.toggleTheme),
      floatingActionButton: _tabIndex == 0
          ? FloatingActionButton(
              heroTag: 'home_add_fab',
              elevation: 4,
              backgroundColor: isDark
                  ? (AppState.instance.amoledMode.value
                      ? kAmoledButtonBg
                      : kSentMessage)
                  : kLightAppBar,
              foregroundColor: isDark ? Colors.white : const Color(0xFFFAF6F0),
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
            )
          : null,
      bottomNavigationBar: _buildBottomNav(context),
      appBar: AppBar(
        leading: Center(
          child: Tooltip(
            message: _showSearch ? 'Close' : 'Search & filter',
            child: Material(
              color: Colors.white.withValues(alpha: _showSearch ? 0.24 : 0.14),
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
                      color: isDark ? Colors.white : const Color(0xFFFAF6F0),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
        backgroundColor: isDark
            ? (AppState.instance.amoledMode.value
                ? kAmoledAppBar
                : kSentMessage)
            : kLightAppBar,
        foregroundColor: isDark ? Colors.white : const Color(0xFFFAF6F0),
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
              fontWeight: FontWeight.w700,
              color: isDark ? Colors.white : const Color(0xFFFAF6F0),
            ),
          ),
        ),
        actions: [
          IconButton(
            tooltip: 'Aurex AI',
            onPressed: () {
              HapticFeedback.selectionClick();
              if (isWideWeb) {
                setState(() {
                  _selectedWebContact = null;
                  _selectedWebChatbot = true;
                });
                return;
              }
              Navigator.push(
                context,
                MaterialPageRoute(builder: (_) => const ChatbotPage()),
              );
            },
            icon: Image.asset(
              'assets/images/ai.png',
              width: 24,
              height: 24,
              color: isDark ? Colors.white : const Color(0xFFFAF6F0),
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
      body: ValueListenableBuilder<String>(
        valueListenable: AppState.instance.homeBackground,
        builder: (_, homeBg, _) => WallpaperBackground(
          value: homeBg,
          scrimOpacity: 0.45,
          child: Column(
        children: [
          const NetworkStatusStrip(),
          ValueListenableBuilder<CallSessionState>(
            valueListenable: CallService.instance.session,
            builder: (_, callState, _) {
              if (!callState.isActive ||
                  callState.status == CallStatus.incomingRinging) {
                return const SizedBox.shrink();
              }
              final m =
                  (callState.elapsedSeconds ~/ 60).toString().padLeft(2, '0');
              final s =
                  (callState.elapsedSeconds % 60).toString().padLeft(2, '0');
              final label = callState.isOnHold
                  ? 'On hold'
                  : (callState.status == CallStatus.connected
                      ? '$m:$s'
                      : (callState.status == CallStatus.connecting
                          ? 'Connecting...'
                          : 'Ringing...'));
              final dotColor = callState.isOnHold
                  ? const Color(0xFFFBBF24)
                  : const Color(0xFF22C55E);
              return Material(
                color: const Color(0xFF0F2B20),
                child: InkWell(
                  onTap: () => CallService.instance.expandCall(),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 14,
                      vertical: 8,
                    ),
                    child: Row(
                      children: [
                        Container(
                          width: 8,
                          height: 8,
                          decoration: BoxDecoration(
                            color: dotColor,
                            shape: BoxShape.circle,
                          ),
                        ),
                        const SizedBox(width: 8),
                        Expanded(
                          child: Text(
                            'Ongoing call • ${callState.title} • $label',
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: GoogleFonts.exo2(
                              color: Colors.white,
                              fontSize: 12.5,
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                        ),
                        Text(
                          'Tap to return',
                          style: GoogleFonts.exo2(
                            color: dotColor,
                            fontSize: 11.5,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                        const SizedBox(width: 8),
                        InkWell(
                          borderRadius: BorderRadius.circular(14),
                          onTap: () {
                            HapticFeedback.mediumImpact();
                            CallService.instance.endCall();
                          },
                          child: Container(
                            padding: const EdgeInsets.all(5),
                            decoration: const BoxDecoration(
                              color: Color(0xFFE53935),
                              shape: BoxShape.circle,
                            ),
                            child: const Icon(
                              Icons.call_end_rounded,
                              size: 14,
                              color: Colors.white,
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              );
            },
          ),
          Expanded(
            child: ValueListenableBuilder<Map<String, dynamic>>(
              valueListenable: AppState.instance.contacts,
              builder: (_, contactsData, _) {
          final count = contactsData['contact_count'] as int?;
          final list = contactsData['contacts'];
          final contactsList = list is List
              ? list
                  .whereType<Map>()
                  .map((e) => Map<String, dynamic>.from(e))
                  .toList()
              : <Map<String, dynamic>>[];

          return IndexedStack(
            index: _tabIndex,
            children: [
              SnapchatStyleRefresh(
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
                                  'Start a private chat or create a group',
                                  style: GoogleFonts.josefinSans(
                                    fontSize: 13,
                                    color: AppThemeColors.of(context)
                                        .textSecondary,
                                  ),
                                ),
                                const SizedBox(height: 18),
                                ElevatedButton.icon(
                                  onPressed: () {
                                    HapticFeedback.selectionClick();
                                    Navigator.push(
                                      context,
                                      MaterialPageRoute(
                                        builder: (_) => const AddContactPage(),
                                      ),
                                    );
                                  },
                                  style: ElevatedButton.styleFrom(
                                    backgroundColor: isDark
                                        ? kPrimaryVariant
                                        : kLightAppBar,
                                    foregroundColor: isDark
                                        ? Colors.white
                                        : const Color(0xFFFAF6F0),
                                    elevation: 0,
                                    padding: const EdgeInsets.symmetric(
                                      horizontal: 18,
                                      vertical: 11,
                                    ),
                                    shape: RoundedRectangleBorder(
                                      borderRadius: BorderRadius.circular(14),
                                    ),
                                  ),
                                  icon: const Icon(
                                    Icons.person_add_alt_1_rounded,
                                    size: 18,
                                  ),
                                  label: Text(
                                    'Add a contact',
                                    style: GoogleFonts.josefinSans(
                                      fontSize: 14,
                                      fontWeight: FontWeight.w600,
                                    ),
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
                          return ValueListenableBuilder<Map<String, String>>(
                            valueListenable: AppState.instance.typingChats,
                            builder: (_, typingMap, _) {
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

                              final onlineFriends = list
                                  .whereType<Map>()
                                  .map((e) => Map<String, dynamic>.from(e))
                                  .where((ct) {
                                if (ct['group'] == true) return false;
                                final cid = (ct['id'] ?? ct['user_id'])
                                        ?.toString() ??
                                    '';
                                return cid.isNotEmpty &&
                                    onlineMap[cid] == true;
                              }).toList();

                              return Column(
                                children: [
                                  ValueListenableBuilder<bool>(
                                    valueListenable:
                                        AppState.instance.showOnlineStrip,
                                    builder: (_, showStrip, _) =>
                                        (showStrip &&
                                                !_showSearch &&
                                                onlineFriends.isNotEmpty)
                                            ? _buildOnlineNowStrip(
                                                context,
                                                onlineFriends,
                                                isWideWeb: isWideWeb,
                                              )
                                            : const SizedBox.shrink(),
                                  ),
                                  if (!_showSearch)
                                    AeraNotesStrip(
                                      contacts: list
                                          .whereType<Map>()
                                          .map((e) =>
                                              Map<String, dynamic>.from(e))
                                          .toList(),
                                    ),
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
                                                    onChanged: (v) {
                                                      setState(
                                                        () => _searchQuery = v
                                                            .trim()
                                                            .toLowerCase(),
                                                      );
                                                      _scheduleSemanticSearch(v);
                                                    },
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
                                                        borderSide: BorderSide(
                                                          color: c.buttonBg,
                                                          width: 1.3,
                                                        ),
                                                      ),
                                                    ),
                                                  ),
                                                ),
                                                const SizedBox(height: 6),
                                                SingleChildScrollView(
                                                  scrollDirection:
                                                      Axis.horizontal,
                                                  child: Row(
                                                  children: [
                                                    for (final entry
                                                        in const [
                                                        (0, 'All'),
                                                        (1, 'Unread'),
                                                        (2, 'Groups'),
                                                        (3, 'Meaning'),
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
                                                                  ? c.buttonFg
                                                                  : c.textSecondary,
                                                            ),
                                                          ),
                                                          selected:
                                                              _filterIndex ==
                                                                  entry.$1,
                                                          selectedColor:
                                                              c.buttonBg,
                                                          checkmarkColor:
                                                              c.buttonFg,
                                                          backgroundColor:
                                                              c.surface,
                                                          side: BorderSide(
                                                            color:
                                                                _filterIndex ==
                                                                        entry.$1
                                                                    ? c.buttonBg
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
                                                          onSelected: (_) {
                                                            setState(
                                                              () => _filterIndex =
                                                                  entry.$1,
                                                            );
                                                            _scheduleSemanticSearch(
                                                              _searchQuery,
                                                            );
                                                          },
                                                        ),
                                                      ),
                                                  ],
                                                ),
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
                                    child: _filterIndex == 3
                                        ? _buildHomeSemanticResults(c)
                                        : items.isEmpty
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
                                              final chatId =
                                                  contact['chat_id']
                                                          ?.toString() ??
                                                      '';
                                              final isOnline = onlineMap[
                                                      contact['id']
                                                          ?.toString()] ??
                                                  false;
                                              final typingUid =
                                                  typingMap[chatId];
                                              final isTyping =
                                                  typingUid != null;
                                              String? typingLabel;
                                              String? typingAvatarSource;
                                              if (contact['group'] == true) {
                                                if (typingUid == 'Aurex' ||
                                                    typingUid == 'chatbot') {
                                                  typingLabel =
                                                      'Aurex is typing';
                                                  typingAvatarSource =
                                                      'asset:assets/images/ai.png';
                                                } else if (typingUid != null) {
                                                  typingLabel =
                                                      '${typingUid.split('@').first} is typing';
                                                }
                                              }
                                              return ContactTile(
                                                contact: contact,
                                                isOnline: isOnline,
                                                isTyping: isTyping,
                                                typingLabel: typingLabel,
                                                typingAvatarSource:
                                                    typingAvatarSource,
                                                onClearChat: () =>
                                                    _clearContactChat(contact),
                                                onDelete: () =>
                                                    _deleteContact(contact),
                                                 onTap: () {
                                                  if (isWideWeb) {
                                                    setState(() {
                                                      _selectedWebChatbot =
                                                          false;
                                                      _selectedWebContact =
                                                          contact;
                                                    });
                                                    return;
                                                  }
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
                          );
                        },
                      ),
            ),
          ),
              SnapsPage(contacts: contactsList),
              NotesStoriesPage(contacts: contactsList),
            ],
          );
        },
      ),
          ),
        ],
      ),
      ),
      ),
    );

    if (!isWideWeb) return homeScaffold;

    return Row(
      children: [
        SizedBox(width: 360, child: homeScaffold),
        VerticalDivider(
          width: 1,
          thickness: 1,
          color: AppThemeColors.of(context).border,
        ),
        Expanded(child: _buildWebDetailPane(isDark)),
      ],
    );
  }

  Widget _buildBottomNav(BuildContext context) {
    final c = AppThemeColors.of(context);
    final myEmail = AuthService.instance.currentEmail ?? '';
    final navBg = c.isDark
        ? (c.isAmoled ? const Color(0xFF000000) : const Color(0xFF0B1326))
        : const Color(0xFFF6F0E4);
    final activeColor = c.isDark
        ? (c.isAmoled ? Colors.white : kAccent)
        : kLightAppBar;
    final inactiveColor = c.textSecondary.withValues(alpha: c.isDark ? 0.62 : 0.68);
    final dotColor = c.isDark
        ? const Color(0xFFFB7185)
        : const Color(0xFFB5455E);

    return Container(
      decoration: BoxDecoration(
        color: navBg,
        border: Border(
          top: BorderSide(
            color: c.isDark
                ? Colors.white.withValues(alpha: c.isAmoled ? 0.09 : 0.07)
                : kLightBorder.withValues(alpha: 0.7),
            width: 0.6,
          ),
        ),
      ),
      child: SafeArea(
        top: false,
        child: SizedBox(
          height: 56,
          child: Row(
            children: [
              _BottomNavItem(
                label: 'Chats',
                icon: CupertinoIcons.chat_bubble_2,
                activeIcon: CupertinoIcons.chat_bubble_2_fill,
                selected: _tabIndex == 0,
                activeColor: activeColor,
                inactiveColor: inactiveColor,
                dotColor: dotColor,
                onTap: () {
                  HapticFeedback.selectionClick();
                  setState(() => _tabIndex = 0);
                },
              ),
              ValueListenableBuilder<List<AeraSnap>>(
                valueListenable: SnapsService.instance.snaps,
                builder: (_, _, _) => ValueListenableBuilder<Set<String>>(
                  valueListenable: SnapsService.instance.openedIds,
                  builder: (_, _, _) {
                    final unopened =
                        SnapsService.instance.unopenedCountFor(myEmail);
                    return _BottomNavItem(
                      label: 'Wisp',
                      icon: Icons.motion_photos_on_outlined,
                      activeIcon: Icons.motion_photos_on_rounded,
                      selected: _tabIndex == 1,
                      badgeCount: unopened,
                      activeColor: activeColor,
                      inactiveColor: inactiveColor,
                      dotColor: dotColor,
                      onTap: () {
                        HapticFeedback.selectionClick();
                        setState(() {
                          _showSearch = false;
                          _tabIndex = 1;
                        });
                      },
                    );
                  },
                ),
              ),
              _BottomNavItem(
                label: 'Loom',
                icon: CupertinoIcons.rectangle_stack,
                activeIcon: CupertinoIcons.rectangle_stack_fill,
                selected: _tabIndex == 2,
                activeColor: activeColor,
                inactiveColor: inactiveColor,
                dotColor: dotColor,
                onTap: () {
                  HapticFeedback.selectionClick();
                  setState(() {
                    _showSearch = false;
                    _tabIndex = 2;
                  });
                },
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildWebDetailPane(bool isDark) {
    if (_selectedWebChatbot) {
      return const ChatbotPage(key: ValueKey('web_chatbot'), embedded: true);
    }
    final selected = _selectedWebContact;
    if (selected != null) {
      if (selected['group'] == true) {
        final chatId = selected['chat_id']?.toString() ?? '';
        return GroupChatPage(
          key: ValueKey('grp_$chatId'),
          chatId: chatId,
          embedded: true,
        );
      }
      final contactId = selected['id']?.toString() ?? '';
      return ChatPage(
        key: ValueKey('dm_$contactId'),
        contactId: contactId,
        embedded: true,
      );
    }

    final c = AppThemeColors.of(context);
    return Scaffold(
      backgroundColor: c.background,
      body: Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              'Aera',
              style: GoogleFonts.moiraiOne(
                letterSpacing: 8,
                fontSize: 48,
                color: c.textPrimary.withValues(alpha: 0.85),
              ),
            ),
            const SizedBox(height: 10),
            Text(
              'Select a conversation to start messaging',
              style: GoogleFonts.josefinSans(
                fontSize: 15,
                color: c.textSecondary,
              ),
            ),
            const SizedBox(height: 22),
            FilledButton.icon(
              onPressed: () {
                setState(() {
                  _selectedWebContact = null;
                  _selectedWebChatbot = true;
                });
              },
              style: FilledButton.styleFrom(
                backgroundColor: c.buttonBg,
                foregroundColor: c.buttonFg,
                padding: const EdgeInsets.symmetric(
                  horizontal: 20,
                  vertical: 12,
                ),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(14),
                ),
              ),
              icon: Image.asset(
                'assets/images/ai.png',
                width: 20,
                height: 20,
                color: c.buttonFg,
              ),
              label: Text(
                'Open Aurex AI',
                style: GoogleFonts.josefinSans(
                  fontSize: 14.5,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _BottomNavItem extends StatelessWidget {
  final String label;
  final IconData icon;
  final IconData activeIcon;
  final bool selected;
  final int badgeCount;
  final Color activeColor;
  final Color inactiveColor;
  final Color dotColor;
  final VoidCallback onTap;

  const _BottomNavItem({
    required this.label,
    required this.icon,
    required this.activeIcon,
    required this.selected,
    required this.activeColor,
    required this.inactiveColor,
    required this.dotColor,
    required this.onTap,
    this.badgeCount = 0,
  });

  @override
  Widget build(BuildContext context) {
    final fg = selected ? activeColor : inactiveColor;
    return Expanded(
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: onTap,
        child: Column(
          children: [
            AnimatedContainer(
              duration: const Duration(milliseconds: 200),
              curve: Curves.easeOutCubic,
              height: 2.5,
              width: selected ? 22 : 0,
              decoration: BoxDecoration(
                color: activeColor,
                borderRadius: BorderRadius.circular(2),
              ),
            ),
            const Spacer(),
            Stack(
              clipBehavior: Clip.none,
              children: [
                AnimatedScale(
                  scale: selected ? 1.06 : 1.0,
                  duration: const Duration(milliseconds: 160),
                  curve: Curves.easeOutCubic,
                  child: Icon(
                    selected ? activeIcon : icon,
                    size: 21,
                    color: fg,
                  ),
                ),
                if (badgeCount > 0)
                  Positioned(
                    right: -4,
                    top: -2,
                    child: Container(
                      width: 6.5,
                      height: 6.5,
                      decoration: BoxDecoration(
                        color: dotColor,
                        shape: BoxShape.circle,
                      ),
                    ),
                  ),
              ],
            ),
            const SizedBox(height: 3.5),
            Text(
              label,
              style: GoogleFonts.josefinSans(
                fontSize: 11,
                letterSpacing: selected ? 0.35 : 0.15,
                fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
                color: fg,
              ),
            ),
            const SizedBox(height: 6),
          ],
        ),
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
