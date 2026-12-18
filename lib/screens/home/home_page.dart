import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/screens/auth/login_page.dart';
import 'package:aera/screens/chat/chat_page.dart';
import 'package:aera/screens/chat/chatbot_page.dart';
import 'package:aera/screens/chat/group_chat_page.dart';
import 'package:aera/screens/contacts/add_contact_page.dart';
import 'package:aera/screens/home/widgets/contact_tile.dart';
import 'package:aera/screens/home/widgets/home_drawer.dart';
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
    chatApi.setOffline();
    super.dispose();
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
        elevation: 30,
        backgroundColor: kSentMessage,
        foregroundColor: const Color.fromARGB(255, 171, 195, 229),
        onPressed: () {
          HapticFeedback.heavyImpact();
          Navigator.push(
            context,
            MaterialPageRoute(builder: (_) => const AddContactPage()),
          );
        },
        child: const Icon(Icons.person_add_alt_1),
      ),
      appBar: AppBar(
        leading: IconButton(
          onPressed: () {
            HapticFeedback.selectionClick();
            widget.toggleTheme();
          },
          icon: Icon(
            isDark ? Icons.dark_mode_outlined : Icons.light_mode_outlined,
            size: 25,
          ),
        ),
        backgroundColor: isDark ? kSentMessage : kTextHint,
        centerTitle: true,
        elevation: 2,
        title: Text(
          'Aera',
          style: GoogleFonts.moiraiOne(
            letterSpacing: 17,
            fontSize: 20,
            fontWeight: FontWeight.bold,
          ),
        ),
        actions: [
          InkWell(
            borderRadius: BorderRadius.circular(17),
            onTap: () {
              HapticFeedback.heavyImpact();
              Navigator.push(
                context,
                MaterialPageRoute(builder: (_) => const ChatbotPage()),
              );
            },
            child: CircleAvatar(
              maxRadius: 15,
              backgroundColor: isDark ? kSentMessage : kTextHint,
              child: Image.asset(
                'assets/images/ai.png',
                color: isDark ? Colors.white : Colors.black,
              ),
            ),
          ),
          const SizedBox(width: 15),
          Builder(
            builder: (scaffoldContext) => GestureDetector(
              onTap: () {
                HapticFeedback.lightImpact();
                Scaffold.of(scaffoldContext).openDrawer();
              },
              child: Padding(
                padding: const EdgeInsets.only(right: 10),
                child: UserAvatar(
                  imageUrl: photoUrl,
                  size: 43,
                  borderRadius: 13,
                ),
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
            child: count == null
                ? ListView(
                    physics: const BouncingScrollPhysics(
                      parent: AlwaysScrollableScrollPhysics(),
                    ),
                    children: [
                      const SizedBox(height: 260),
                      Center(
                        child: Lottie.asset('assets/lotties/Sandy_Loading.json'),
                      ),
                    ],
                  )
                : (count == 0 || list is! List || list.isEmpty)
                    ? ListView(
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
                          return ListView.builder(
                            physics: const BouncingScrollPhysics(
                              parent: AlwaysScrollableScrollPhysics(),
                            ),
                            itemCount: list.length,
                            itemBuilder: (_, index) {
                              final contact = Map<String, dynamic>.from(
                                list[index] as Map,
                              );
                              final isOnline =
                                  onlineMap[contact['id']?.toString()] ?? false;
                              return ContactTile(
                                contact: contact,
                                isOnline: isOnline,
                                onClearChat: () => _clearContactChat(contact),
                                onDelete: () => _deleteContact(contact),
                                onTap: () {
                                  Navigator.push(
                                    context,
                                    MaterialPageRoute(
                                      builder: (_) => contact['group'] == true
                                          ? GroupChatPage(
                                              chatId: contact['chat_id'].toString(),
                                            )
                                          : ChatPage(
                                              contactId: contact['id'].toString(),
                                            ),
                                    ),
                                  );
                                },
                              );
                            },
                          );
                        },
                      ),
          );
        },
      ),
    );
  }
}
