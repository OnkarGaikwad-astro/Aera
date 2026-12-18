import 'dart:async';
import 'dart:io';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/media_service.dart';
import 'package:aera/core/services/sound_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/screens/contacts/contact_info_page.dart';
import 'package:aera/widgets/chat/chat_input_bar.dart';
import 'package:aera/widgets/chat/message_bubble.dart';
import 'package:aera/widgets/chat/typing_indicator.dart';
import 'package:aera/widgets/message_tile.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:firebase_messaging/firebase_messaging.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

class ChatPage extends StatefulWidget {
  final String contactId;

  const ChatPage({super.key, required this.contactId});

  @override
  State<ChatPage> createState() => _ChatPageState();
}

class _ChatPageState extends State<ChatPage> with WidgetsBindingObserver {
  final TextEditingController _msgController = TextEditingController();
  late final String _chatId;
  late final String _myEmail;
  late final String _myName;

  RealtimeChannel? _presenceChannel;
  RealtimeChannel? _typingChannel;
  RealtimeChannel? _messageChannel;
  StreamSubscription<RemoteMessage>? _fcmSub;
  Timer? _typingTimer;
  Timer? _autoSyncTimer;

  bool _isOnline = false;
  bool _otherUserTyping = false;
  bool _isVecEnabled = false;
  String? _lastSeen;
  File? _selectedImage;
  int? _replyIndex;
  String _draftText = '';
  DateTime? _lastTypingSentAt;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _myEmail = AuthService.instance.currentEmail ?? '';
    _myName = AuthService.instance.currentDisplayName;
    _chatId = MessageParser.buildChatId(_myEmail, widget.contactId);

    _initPresenceAndRealtime();
    _syncNewMessages();
    _markIncomingMessagesSeen();
    _autoSyncTimer = Timer.periodic(const Duration(seconds: 10), (_) {
      if (!mounted) return;
      _syncNewMessages();
      SyncQueueService.instance.flushQueue();
    });
  }

  Future<void> _initPresenceAndRealtime() async {
    final results = await Future.wait([
      chatApi.getUserPresence(widget.contactId),
      chatApi.getLastSeen(widget.contactId),
    ]);
    _isOnline = results[0] == true;
    _lastSeen = results[1] as String?;
    if (mounted) setState(() {});

    final db = Supabase.instance.client;

    _presenceChannel = db
        .channel('presence:${widget.contactId}')
        .onPostgresChanges(
          event: PostgresChangeEvent.all,
          schema: 'public',
          table: 'user_presence',
          filter: PostgresChangeFilter(
            type: PostgresChangeFilterType.eq,
            column: 'user_id',
            value: widget.contactId,
          ),
          callback: (payload) {
            if (!mounted) return;
            setState(() {
              _isOnline = SupabaseChatApi.isPresenceActive(payload.newRecord);
            });
          },
        )
        .subscribe();

    _typingChannel = db
        .channel('typing:$_chatId')
        .onPostgresChanges(
          event: PostgresChangeEvent.all,
          schema: 'public',
          table: 'typing_status',
          filter: PostgresChangeFilter(
            type: PostgresChangeFilterType.eq,
            column: 'chat_id',
            value: _chatId,
          ),
          callback: (payload) {
            final data = payload.newRecord;
            if (data['user_id'] == _myEmail || !mounted) return;
            setState(() {
              _otherUserTyping = data['is_typing'] == true;
            });
          },
        )
        .subscribe();

    _messageChannel = db
        .channel('messages:$_chatId')
        .onPostgresChanges(
          event: PostgresChangeEvent.all,
          schema: 'public',
          table: 'messages',
          filter: PostgresChangeFilter(
            type: PostgresChangeFilterType.eq,
            column: 'chat_id',
            value: _chatId,
          ),
          callback: _handleRealtimeMessage,
        )
        .subscribe();

    _fcmSub = FirebaseMessaging.onMessage.listen((_) {
      if (mounted) _syncNewMessages();
    });
  }

  void _handleRealtimeMessage(PostgresChangePayload payload) {
    if (payload.eventType == PostgresChangeEvent.delete) {
      final convoId = payload.oldRecord['conversation_id'];
      AppState.instance.removeMessage(_chatId, convoId);
      return;
    }

    final record = payload.newRecord;
    if (record.isEmpty) return;

    final members = record['members'];
    if (members is List && !members.contains(_myEmail)) {
      AppState.instance.removeMessage(_chatId, record['conversation_id']);
      return;
    }

    final mapped = chatApi.mapMessageRow(record, _myEmail);
    if (payload.eventType == PostgresChangeEvent.insert) {
      AppState.instance.appendMessage(_chatId, mapped);
      if (mapped['user_sent'] == 'no') {
        SoundService.instance.playReceive();
        chatApi.markMsgSeen(
          _chatId,
          mapped['conversation_id'],
          mapped['msg_seen'],
        );
        chatApi.markLastMsgSeen(_chatId);
      }
    } else if (payload.eventType == PostgresChangeEvent.update) {
      AppState.instance.updateMessage(_chatId, mapped);
    }
  }

  Future<void> _syncNewMessages() async {
    final lastTs = AppState.instance.getLastTimestamp(_chatId);
    final newMsgs = await chatApi.syncNewMessages(
      _chatId,
      afterTimestamp: lastTs,
    );
    if (newMsgs.isNotEmpty) {
      _markIncomingMessagesSeen();
    }
  }

  void _markIncomingMessagesSeen() {
    AppState.instance.markChatSeenLocally(_chatId, _myEmail);
    chatApi.markLastMsgSeen(_chatId);
    final messages = AppState.instance.getChatMessages(_chatId);
    for (final msg in messages) {
      if (msg['user_sent'] == 'no') {
        final seenMap = MessageParser.decodeSeenMap(msg['msg_seen']);
        if (seenMap[_myEmail] == false) {
          chatApi.markMsgSeen(_chatId, msg['conversation_id'], msg['msg_seen']);
        }
      }
    }
  }

  void _onTypingChanged(String value) {
    setState(() => _draftText = value);
    if (value.trim().isEmpty) {
      _typingTimer?.cancel();
      _lastTypingSentAt = null;
      chatApi.setTypingStatus(_chatId, false);
      return;
    }

    final now = DateTime.now();
    if (_lastTypingSentAt == null ||
        now.difference(_lastTypingSentAt!) > const Duration(milliseconds: 1200)) {
      _lastTypingSentAt = now;
      chatApi.setTypingStatus(_chatId, true);
    }

    _typingTimer?.cancel();
    _typingTimer = Timer(const Duration(milliseconds: 1500), () {
      _lastTypingSentAt = null;
      chatApi.setTypingStatus(_chatId, false);
    });
  }

  Future<void> _handleSend() async {
    final text = _msgController.text.trim();
    final imageFile = _selectedImage;
    final replyIdx = _replyIndex;
    final currentMessages = AppState.instance.getChatMessages(_chatId);

    if (text.isEmpty && imageFile == null) return;

    _typingTimer?.cancel();
    _lastTypingSentAt = null;
    chatApi.setTypingStatus(_chatId, false);

    _msgController.clear();
    setState(() {
      _draftText = '';
      _replyIndex = null;
    });

    HapticFeedback.heavyImpact();
    SoundService.instance.playSendPop();

    if (imageFile != null) {
      setState(() => _selectedImage = null);
      await SyncQueueService.instance.enqueueDirectImage(
        chatId: _chatId,
        senderEmail: _myEmail,
        receiverId: widget.contactId,
        imagePath: imageFile.path,
        caption: text,
      );
    } else if (replyIdx != null &&
        replyIdx < currentMessages.length &&
        text.isNotEmpty) {
      final target = currentMessages[replyIdx];
      final senderName = (target['sender_name']?.toString() ?? '').isNotEmpty
          ? target['sender_name'].toString()
          : (target['sender_id']?.toString() ?? 'User');
      final encoded = MessageParser.encodeReplyMessage(
        senderName: senderName,
        originalMsg: target['msg']?.toString() ?? '',
        replyText: text,
      );
      await SyncQueueService.instance.enqueueDirectMessage(
        chatId: _chatId,
        senderEmail: _myEmail,
        receiverId: widget.contactId,
        msg: encoded,
        type: 'reply',
        aiPrompt: text.contains('@Aurex')
            ? '{ ${MessageParser.extractDisplayPreview(target['msg']?.toString() ?? '')} } in the curly bracket all text is from another person and i was replying it so based on that text answer me following question dont give other information$text'
            : null,
        useContextSearch: _isVecEnabled,
      );
    } else if (text.isNotEmpty) {
      await SyncQueueService.instance.enqueueDirectMessage(
        chatId: _chatId,
        senderEmail: _myEmail,
        receiverId: widget.contactId,
        msg: text,
        type: 'message',
        aiPrompt: text.contains('@Aurex') ? text : null,
        useContextSearch: _isVecEnabled,
      );
    }
  }

  Future<void> _refreshContacts() async {
    final data = await chatApi.getUserContacts(_myEmail);
    AppState.instance.updateContacts(data);
  }

  Future<void> _clearChat() async {
    final confirmed = await _confirmAction(
      title: 'Clear Chat',
      message: 'Delete all messages in this conversation?',
      confirmLabel: 'Clear',
    );
    if (!confirmed) return;
    await SyncQueueService.instance.enqueueClearChat(chatId: _chatId);
  }

  Future<void> _removeContact() async {
    final confirmed = await _confirmAction(
      title: 'Remove Contact',
      message: 'Remove this contact and clear all chat messages?',
      confirmLabel: 'Remove',
    );
    if (!confirmed) return;
    await SyncQueueService.instance.enqueueRemoveContact(
      myEmail: _myEmail,
      contactId: widget.contactId,
      chatId: _chatId,
    );
    if (mounted) Navigator.pop(context);
  }

  Future<bool> _confirmAction({
    required String title,
    required String message,
    required String confirmLabel,
  }) async {
    final result = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: kSurface,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(18),
          side: const BorderSide(color: kInputBorder),
        ),
        title: Text(
          title,
          style: GoogleFonts.josefinSans(
            fontWeight: FontWeight.w600,
            color: kTextPrimary,
          ),
        ),
        content: Text(
          message,
          style: GoogleFonts.josefinSans(color: kTextSecondary, fontSize: 14),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, false),
            child: Text(
              'Cancel',
              style: GoogleFonts.josefinSans(color: kTextSecondary),
            ),
          ),
          TextButton(
            onPressed: () => Navigator.pop(ctx, true),
            child: Text(
              confirmLabel,
              style: GoogleFonts.josefinSans(
                color: const Color(0xFFD96B6B),
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
    return result == true;
  }

  Future<void> _deleteMessage(dynamic convoId) async {
    HapticFeedback.heavyImpact();
    await SyncQueueService.instance.enqueueDeleteMessage(
      chatId: _chatId,
      convoId: convoId,
    );
  }

  Future<void> _deleteMessageForMe(dynamic convoId) async {
    await SyncQueueService.instance.enqueueDeleteMessageForMe(
      chatId: _chatId,
      convoId: convoId,
    );
  }

  bool _isMessageSeenByOther(Map<String, dynamic> msg) {
    final seenMap = MessageParser.decodeSeenMap(msg['msg_seen']);
    return seenMap[widget.contactId] == true;
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) {
      chatApi.setOnline();
      _syncNewMessages();
    } else if (state == AppLifecycleState.paused ||
        state == AppLifecycleState.detached ||
        state == AppLifecycleState.inactive) {
      chatApi.setOffline();
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _typingTimer?.cancel();
    _autoSyncTimer?.cancel();
    _fcmSub?.cancel();
    _messageChannel?.unsubscribe();
    _typingChannel?.unsubscribe();
    _presenceChannel?.unsubscribe();
    _msgController.dispose();
    chatApi.setTypingStatus(_chatId, false);
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;

    return GestureDetector(
      onTap: () => FocusScope.of(context).unfocus(),
      child: Scaffold(
        resizeToAvoidBottomInset: true,
        appBar: AppBar(
          leading: IconButton(
            onPressed: () {
              HapticFeedback.selectionClick();
              _refreshContacts();
              Navigator.pop(context);
            },
            icon: const Icon(Icons.arrow_back_ios_new_rounded),
          ),
          leadingWidth: 30,
          backgroundColor: isDark ? kSentMessage : kTextHint,
          title: ValueListenableBuilder<Map<String, dynamic>>(
            valueListenable: AppState.instance.contacts,
            builder: (_, _, _) {
              final contact = AppState.instance.findContactById(widget.contactId);
              final name = contact?['name']?.toString() ?? widget.contactId;
              final profilePic =
                  contact?['profile_pic']?.toString() ??
                  AppConstants.defaultAvatarUrl;

              return InkWell(
                borderRadius: BorderRadius.circular(10),
                onTap: () {
                  HapticFeedback.selectionClick();
                  Navigator.push(
                    context,
                    MaterialPageRoute(
                      builder: (_) =>
                          ContactInfoPage(contactId: widget.contactId),
                    ),
                  );
                },
                child: Row(
                  children: [
                    Stack(
                      clipBehavior: Clip.none,
                      children: [
                        Padding(
                          padding: const EdgeInsets.all(4),
                          child: UserAvatar(
                            imageUrl: profilePic,
                            size: 40,
                            borderRadius: 10,
                          ),
                        ),
                        if (_isOnline)
                          Positioned(
                            right: 1,
                            bottom: 1,
                            child: Container(
                              width: 12,
                              height: 12,
                              decoration: BoxDecoration(
                                color: const Color(0xFF4ADE80),
                                shape: BoxShape.circle,
                                border: Border.all(
                                  color: isDark ? kSentMessage : kTextHint,
                                  width: 2,
                                ),
                              ),
                            ),
                          ),
                      ],
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            name,
                            overflow: TextOverflow.ellipsis,
                            style: GoogleFonts.josefinSans(
                              fontWeight: FontWeight.w400,
                              fontSize: 19,
                              color: isDark ? Colors.white : Colors.black,
                            ),
                          ),
                          if (_otherUserTyping ||
                              _isOnline ||
                              (_lastSeen != null && _lastSeen!.isNotEmpty))
                            Text(
                              _otherUserTyping
                                  ? 'Typing...'
                                  : (_isOnline
                                        ? 'Online'
                                        : 'Last seen ${_lastSeen!.replaceAll('\n', ' ').trim()}'),
                              overflow: TextOverflow.ellipsis,
                              style: GoogleFonts.spaceGrotesk(
                                fontSize: 11,
                                color: (_otherUserTyping || _isOnline)
                                    ? const Color(0xFF4ADE80)
                                    : (isDark
                                          ? kTextSecondary
                                          : Colors.black54),
                                fontWeight: FontWeight.w500,
                              ),
                            ),
                        ],
                      ),
                    ),
                  ],
                ),
              );
            },
          ),
          actions: [
            PopupMenuButton<String>(
              color: kSurface,
              elevation: 12,
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(16),
                side: const BorderSide(color: kInputBorder),
              ),
              popUpAnimationStyle: const AnimationStyle(
                duration: Duration(milliseconds: 140),
              ),
              onSelected: (value) async {
                if (value == 'profile') {
                  Navigator.push(
                    context,
                    MaterialPageRoute(
                      builder: (_) =>
                          ContactInfoPage(contactId: widget.contactId),
                    ),
                  );
                } else if (value == 'clear') {
                  await _clearChat();
                } else if (value == 'remove') {
                  await _removeContact();
                }
              },
              itemBuilder: (_) => [
                PopupMenuItem(
                  value: 'profile',
                  child: Row(
                    children: [
                      const Icon(
                        Icons.person_outline_rounded,
                        size: 18,
                        color: kTextPrimary,
                      ),
                      const SizedBox(width: 10),
                      Text(
                        'View Profile',
                        style: GoogleFonts.josefinSans(color: kTextPrimary),
                      ),
                    ],
                  ),
                ),
                PopupMenuItem(
                  value: 'vec',
                  child: StatefulBuilder(
                    builder: (_, setMenuState) => Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        Row(
                          children: [
                            const Icon(
                              Icons.memory_rounded,
                              size: 18,
                              color: kTextPrimary,
                            ),
                            const SizedBox(width: 10),
                            Text(
                              'AI Memory',
                              style: GoogleFonts.josefinSans(
                                color: kTextPrimary,
                              ),
                            ),
                          ],
                        ),
                        Switch(
                          value: _isVecEnabled,
                          activeTrackColor: kPrimaryVariant,
                          onChanged: (value) {
                            setState(() => _isVecEnabled = value);
                            setMenuState(() {});
                            Navigator.pop(context);
                          },
                        ),
                      ],
                    ),
                  ),
                ),
                const PopupMenuDivider(height: 6),
                PopupMenuItem(
                  value: 'clear',
                  child: Row(
                    children: [
                      const Icon(
                        Icons.cleaning_services_outlined,
                        size: 18,
                        color: kTextSecondary,
                      ),
                      const SizedBox(width: 10),
                      Text(
                        'Clear Chat',
                        style: GoogleFonts.josefinSans(color: kTextSecondary),
                      ),
                    ],
                  ),
                ),
                PopupMenuItem(
                  value: 'remove',
                  child: Row(
                    children: [
                      const Icon(
                        Icons.person_remove_outlined,
                        size: 18,
                        color: Color(0xFFD96B6B),
                      ),
                      const SizedBox(width: 10),
                      Text(
                        'Remove Contact',
                        style: GoogleFonts.josefinSans(
                          color: const Color(0xFFD96B6B),
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ],
        ),
        body: ValueListenableBuilder<Map<String, dynamic>>(
          valueListenable: AppState.instance.allChats,
          builder: (_, _, _) {
            final messages = AppState.instance.getChatMessages(_chatId);

            return Stack(
              children: [
                Column(
                  children: [
                    const SizedBox(height: 12),
                    Expanded(
                      child: ListView.builder(
                        reverse: true,
                        physics: const BouncingScrollPhysics(
                          parent: AlwaysScrollableScrollPhysics(),
                        ),
                        itemCount: messages.length,
                        itemBuilder: (_, index) {
                          final realIndex = (messages.length - 1) - index;
                          final msg = messages[realIndex];
                          if ((msg['msg']?.toString() ?? '').isEmpty) {
                            return const SizedBox.shrink();
                          }

                          return MessageTile(
                            message: msg,
                            realIndex: realIndex,
                            onReply: () {
                              HapticFeedback.heavyImpact();
                              setState(() => _replyIndex = realIndex);
                            },
                            child: MessageBubble(
                              message: msg,
                              currentUserName: _myName,
                              isSeen: _isMessageSeenByOther(msg),
                              onReply: () =>
                                  setState(() => _replyIndex = realIndex),
                              onDeleteForEveryone: () =>
                                  _deleteMessage(msg['conversation_id']),
                              onDeleteForMe: () =>
                                  _deleteMessageForMe(msg['conversation_id']),
                              onSaveImage: (url) async {
                                await MediaService.instance
                                    .saveImageToGallery(url);
                              },
                            ),
                          );
                        },
                      ),
                    ),
                    TypingIndicator(isTyping: _otherUserTyping),
                    const SizedBox(height: 69),
                  ],
                ),
                Positioned(
                  bottom: 69,
                  left: 0,
                  right: 0,
                  child: ChatComposeOverlay(
                    currentUserName: _myName,
                    draftText: _draftText,
                    isDark: isDark,
                    selectedImage: _selectedImage,
                    replyingToMessage:
                        _replyIndex != null && _replyIndex! < messages.length
                            ? messages[_replyIndex!]
                            : null,
                    onClearImage: () => setState(() => _selectedImage = null),
                    onCancelReply: () => setState(() => _replyIndex = null),
                  ),
                ),
                Positioned(
                  bottom: 0,
                  left: 0,
                  right: 0,
                  child: ChatInputBar(
                    controller: _msgController,
                    hintText: 'Send across galaxy . . .',
                    onChanged: _onTypingChanged,
                    onSend: _handleSend,
                    onPickImage: () async {
                      HapticFeedback.selectionClick();
                      final img =
                          await MediaService.instance.pickImageFromGallery();
                      if (img != null && mounted) {
                        setState(() => _selectedImage = img);
                      }
                    },
                    onInsertMention: () {
                      HapticFeedback.heavyImpact();
                      if (!_msgController.text.startsWith('@Aurex')) {
                        _msgController.text = '@Aurex ${_msgController.text}';
                      }
                      _msgController.selection = TextSelection.fromPosition(
                        TextPosition(offset: _msgController.text.length),
                      );
                      setState(() => _draftText = _msgController.text);
                    },
                  ),
                ),
              ],
            );
          },
        ),
      ),
    );
  }
}
