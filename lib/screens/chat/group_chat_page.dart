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
import 'package:aera/screens/contacts/group_info_page.dart';
import 'package:aera/widgets/chat/chat_date_separator.dart';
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

class GroupChatPage extends StatefulWidget {
  final String chatId;

  const GroupChatPage({super.key, required this.chatId});

  @override
  State<GroupChatPage> createState() => _GroupChatPageState();
}

class _GroupChatPageState extends State<GroupChatPage>
    with WidgetsBindingObserver {
  final TextEditingController _msgController = TextEditingController();
  final ScrollController _scrollController = ScrollController();
  late final String _myEmail;
  late final String _myName;

  RealtimeChannel? _messageChannel;
  RealtimeChannel? _typingChannel;
  StreamSubscription<RemoteMessage>? _fcmSub;
  Timer? _typingTimer;
  Timer? _autoSyncTimer;

  String _groupName = 'Group';
  int _memberCount = 0;
  bool _otherUserTyping = false;
  bool _showScrollToBottom = false;
  File? _selectedImage;
  int? _replyIndex;
  String _draftText = '';
  DateTime? _lastTypingSentAt;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _scrollController.addListener(_handleScroll);
    _myEmail = AuthService.instance.currentEmail ?? '';
    _myName = AuthService.instance.currentDisplayName;

    _resolveGroupName();
    _loadMemberCount();
    chatApi.setOnline();
    _initRealtime();
    _syncNewMessages();
    _markIncomingMessagesSeen();
    _autoSyncTimer = Timer.periodic(const Duration(seconds: 10), (_) {
      if (!mounted) return;
      _syncNewMessages();
      SyncQueueService.instance.flushQueue();
    });
  }

  void _resolveGroupName() {
    final contact = AppState.instance.findContactByChatId(widget.chatId);
    if (contact != null && contact['name'] != null) {
      _groupName = contact['name'].toString();
    }
  }

  Future<void> _loadMemberCount() async {
    try {
      final members = await chatApi.getGroupMembers(widget.chatId);
      if (mounted) setState(() => _memberCount = members.length);
    } catch (_) {}
  }

  void _initRealtime() {
    final db = Supabase.instance.client;

    _typingChannel = db
        .channel('typing:${widget.chatId}')
        .onPostgresChanges(
          event: PostgresChangeEvent.all,
          schema: 'public',
          table: 'typing_status',
          filter: PostgresChangeFilter(
            type: PostgresChangeFilterType.eq,
            column: 'chat_id',
            value: widget.chatId,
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
        .channel('messages:${widget.chatId}')
        .onPostgresChanges(
          event: PostgresChangeEvent.all,
          schema: 'public',
          table: 'messages',
          filter: PostgresChangeFilter(
            type: PostgresChangeFilterType.eq,
            column: 'chat_id',
            value: widget.chatId,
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
      AppState.instance.removeMessage(
        widget.chatId,
        payload.oldRecord['conversation_id'],
      );
      return;
    }

    final record = payload.newRecord;
    if (record.isEmpty) return;

    final members = record['members'];
    if (members is List && !members.contains(_myEmail)) {
      AppState.instance.removeMessage(widget.chatId, record['conversation_id']);
      return;
    }

    final mapped = chatApi.mapMessageRow(record, _myEmail);
    if (payload.eventType == PostgresChangeEvent.insert) {
      AppState.instance.appendMessage(widget.chatId, mapped);
      if (mapped['user_sent'] == 'no') {
        SoundService.instance.playReceive();
        chatApi.markMsgSeen(
          widget.chatId,
          mapped['conversation_id'],
          mapped['msg_seen'],
        );
        chatApi.markLastMsgSeen(widget.chatId);
      }
    } else if (payload.eventType == PostgresChangeEvent.update) {
      AppState.instance.updateMessage(widget.chatId, mapped);
    }
  }

  Future<void> _syncNewMessages() async {
    final lastTs = AppState.instance.getLastTimestamp(widget.chatId);
    final newMsgs = await chatApi.syncNewMessages(
      widget.chatId,
      afterTimestamp: lastTs,
    );
    if (newMsgs.isNotEmpty) {
      _markIncomingMessagesSeen();
    }
  }

  void _markIncomingMessagesSeen() {
    AppState.instance.markChatSeenLocally(widget.chatId, _myEmail);
    chatApi.markLastMsgSeen(widget.chatId);
    final messages = AppState.instance.getChatMessages(widget.chatId);
    for (final msg in messages) {
      if (msg['user_sent'] == 'no') {
        final seenMap = MessageParser.decodeSeenMap(msg['msg_seen']);
        if (seenMap[_myEmail] == false) {
          chatApi.markMsgSeen(
            widget.chatId,
            msg['conversation_id'],
            msg['msg_seen'],
          );
        }
      }
    }
  }

  void _onTypingChanged(String value) {
    setState(() => _draftText = value);
    if (value.trim().isEmpty) {
      _typingTimer?.cancel();
      _lastTypingSentAt = null;
      chatApi.setTypingStatus(widget.chatId, false);
      return;
    }

    final now = DateTime.now();
    if (_lastTypingSentAt == null ||
        now.difference(_lastTypingSentAt!) > const Duration(milliseconds: 1200)) {
      _lastTypingSentAt = now;
      chatApi.setTypingStatus(widget.chatId, true);
    }

    _typingTimer?.cancel();
    _typingTimer = Timer(const Duration(milliseconds: 1500), () {
      _lastTypingSentAt = null;
      chatApi.setTypingStatus(widget.chatId, false);
    });
  }

  Future<void> _handleSend() async {
    final text = _msgController.text.trim();
    final imageFile = _selectedImage;
    final replyIdx = _replyIndex;
    final currentMessages = AppState.instance.getChatMessages(widget.chatId);

    if (text.isEmpty && imageFile == null) return;

    _typingTimer?.cancel();
    _lastTypingSentAt = null;
    chatApi.setTypingStatus(widget.chatId, false);

    _msgController.clear();
    setState(() {
      _draftText = '';
      _replyIndex = null;
    });

    HapticFeedback.heavyImpact();
    SoundService.instance.playSendPop();

    if (imageFile != null) {
      setState(() => _selectedImage = null);
      await SyncQueueService.instance.enqueueGroupImage(
        chatId: widget.chatId,
        senderEmail: _myEmail,
        groupName: _groupName,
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
      await SyncQueueService.instance.enqueueGroupMessage(
        chatId: widget.chatId,
        senderEmail: _myEmail,
        groupName: _groupName,
        msg: encoded,
        type: 'reply',
        aiPrompt: text.contains('@Aurex')
            ? '{ ${MessageParser.extractDisplayPreview(target['msg']?.toString() ?? '')} } in the curly bracket all text is from another person and i was replying it so based on that text answer me following question dont give other information$text'
            : null,
      );
    } else if (text.isNotEmpty) {
      await SyncQueueService.instance.enqueueGroupMessage(
        chatId: widget.chatId,
        senderEmail: _myEmail,
        groupName: _groupName,
        msg: text,
        type: 'message',
        aiPrompt: text.contains('@Aurex') ? text : null,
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
      message: 'Delete all messages in this group?',
      confirmLabel: 'Clear',
    );
    if (!confirmed) return;
    await SyncQueueService.instance.enqueueClearChat(chatId: widget.chatId);
  }

  Future<void> _leaveGroup() async {
    final confirmed = await _confirmAction(
      title: 'Leave Group',
      message: 'Are you sure you want to leave "$_groupName"?',
      confirmLabel: 'Leave',
    );
    if (!confirmed) return;
    await SyncQueueService.instance.enqueueLeaveGroup(
      myEmail: _myEmail,
      chatId: widget.chatId,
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
      chatId: widget.chatId,
      convoId: convoId,
    );
  }

  Future<void> _deleteMessageForMe(dynamic convoId) async {
    await SyncQueueService.instance.enqueueDeleteMessageForMe(
      chatId: widget.chatId,
      convoId: convoId,
    );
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
    _scrollController.removeListener(_handleScroll);
    _scrollController.dispose();
    _msgController.dispose();
    chatApi.setTypingStatus(widget.chatId, false);
    super.dispose();
  }

  void _handleScroll() {
    if (!_scrollController.hasClients) return;
    final shouldShow = _scrollController.offset > 280;
    if (shouldShow != _showScrollToBottom && mounted) {
      setState(() => _showScrollToBottom = shouldShow);
    }
  }

  void _scrollToBottom() {
    if (!_scrollController.hasClients) return;
    _scrollController.animateTo(
      0,
      duration: const Duration(milliseconds: 280),
      curve: Curves.easeOutCubic,
    );
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final isDark = c.isDark;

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
            icon: const Icon(Icons.arrow_back_ios_new_rounded, size: 20),
          ),
          leadingWidth: 36,
          backgroundColor: isDark ? kSentMessage : kTextHint,
          foregroundColor: Colors.white,
          elevation: 0,
          scrolledUnderElevation: 0,
          bottom: appBarDivider(context),
          title: ValueListenableBuilder<Map<String, dynamic>>(
            valueListenable: AppState.instance.contacts,
            builder: (_, _, _) {
              final contact = AppState.instance.findContactByChatId(widget.chatId);
              final name = contact?['name']?.toString() ?? _groupName;
              final profilePic =
                  contact?['profile_pic']?.toString() ??
                  AppConstants.defaultAvatarUrl;
              _groupName = name;

              return InkWell(
                borderRadius: BorderRadius.circular(10),
                onTap: () {
                  HapticFeedback.selectionClick();
                  Navigator.push(
                    context,
                    MaterialPageRoute(
                      builder: (_) => GroupInfoPage(chatId: widget.chatId),
                    ),
                  );
                },
                child: Row(
                  children: [
                    Padding(
                      padding: const EdgeInsets.all(4),
                      child: UserAvatar(
                        imageUrl: profilePic,
                        size: 40,
                        borderRadius: 10,
                      ),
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
                              fontWeight: FontWeight.w500,
                              fontSize: 18.5,
                              color: Colors.white,
                            ),
                          ),
                          Text(
                            _otherUserTyping
                                ? 'Typing...'
                                : (_memberCount > 0
                                    ? '$_memberCount member${_memberCount == 1 ? '' : 's'} • Tap for info'
                                    : 'Tap for group info'),
                            overflow: TextOverflow.ellipsis,
                            style: GoogleFonts.spaceGrotesk(
                              fontSize: 11,
                              color: _otherUserTyping
                                  ? const Color(0xFF4ADE80)
                                  : Colors.white70,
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
              icon: const Icon(Icons.more_vert_rounded, size: 22),
              offset: const Offset(0, 46),
              color: c.surface,
              elevation: 6,
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(16),
                side: BorderSide(color: c.border),
              ),
              popUpAnimationStyle: const AnimationStyle(
                duration: Duration(milliseconds: 140),
              ),
              onSelected: (value) async {
                if (value == 'info') {
                  Navigator.push(
                    context,
                    MaterialPageRoute(
                      builder: (_) => GroupInfoPage(chatId: widget.chatId),
                    ),
                  );
                } else if (value == 'sync') {
                  await _syncNewMessages();
                  await SyncQueueService.instance.flushQueue();
                } else if (value == 'copy_code') {
                  final messenger = ScaffoldMessenger.of(context);
                  await Clipboard.setData(ClipboardData(text: widget.chatId));
                  if (mounted) {
                    messenger.showSnackBar(
                      const SnackBar(
                        content: Text('Group code copied'),
                        duration: Duration(seconds: 1),
                      ),
                    );
                  }
                } else if (value == 'clear') {
                  await _clearChat();
                } else if (value == 'leave') {
                  await _leaveGroup();
                }
              },
              itemBuilder: (_) => [
                PopupMenuItem(
                  value: 'info',
                  child: Row(
                    children: [
                      Icon(
                        Icons.info_outline_rounded,
                        size: 18,
                        color: c.textPrimary,
                      ),
                      const SizedBox(width: 10),
                      Text(
                        'Group Info',
                        style: GoogleFonts.josefinSans(
                          color: c.textPrimary,
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                    ],
                  ),
                ),
                PopupMenuItem(
                  value: 'sync',
                  child: Row(
                    children: [
                      Icon(
                        Icons.sync_rounded,
                        size: 18,
                        color: c.textPrimary,
                      ),
                      const SizedBox(width: 10),
                      Text(
                        'Sync Messages',
                        style: GoogleFonts.josefinSans(
                          color: c.textPrimary,
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                    ],
                  ),
                ),
                PopupMenuItem(
                  value: 'copy_code',
                  child: Row(
                    children: [
                      Icon(
                        Icons.copy_rounded,
                        size: 18,
                        color: c.textPrimary,
                      ),
                      const SizedBox(width: 10),
                      Text(
                        'Copy Group Code',
                        style: GoogleFonts.josefinSans(
                          color: c.textPrimary,
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                    ],
                  ),
                ),
                const PopupMenuDivider(height: 6),
                PopupMenuItem(
                  value: 'clear',
                  child: Row(
                    children: [
                      Icon(
                        Icons.cleaning_services_outlined,
                        size: 18,
                        color: c.textSecondary,
                      ),
                      const SizedBox(width: 10),
                      Text(
                        'Clear Chat',
                        style: GoogleFonts.josefinSans(
                          color: c.textSecondary,
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                    ],
                  ),
                ),
                PopupMenuItem(
                  value: 'leave',
                  child: Row(
                    children: [
                      const Icon(
                        Icons.exit_to_app_rounded,
                        size: 18,
                        color: Color(0xFFD96B6B),
                      ),
                      const SizedBox(width: 10),
                      Text(
                        'Leave Group',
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
            final messages = AppState.instance.getChatMessages(widget.chatId);

            return Stack(
              children: [
                Column(
                  children: [
                    const SizedBox(height: 12),
                    Expanded(
                      child: messages.isEmpty
                          ? Center(
                              child: Padding(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 32,
                                ),
                                child: Column(
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    Icon(
                                      Icons.group_outlined,
                                      size: 42,
                                      color: c.textSecondary
                                          .withValues(alpha: 0.6),
                                    ),
                                    const SizedBox(height: 12),
                                    Text(
                                      'No messages yet',
                                      style: GoogleFonts.josefinSans(
                                        fontSize: 16,
                                        fontWeight: FontWeight.w500,
                                        color: c.textPrimary,
                                      ),
                                    ),
                                    const SizedBox(height: 4),
                                    Text(
                                      'Start the conversation in $_groupName',
                                      textAlign: TextAlign.center,
                                      style: GoogleFonts.josefinSans(
                                        fontSize: 13,
                                        color: c.textSecondary,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            )
                          : ListView.builder(
                              controller: _scrollController,
                              reverse: true,
                              padding: const EdgeInsets.only(bottom: 8),
                              physics: const BouncingScrollPhysics(
                                parent: AlwaysScrollableScrollPhysics(),
                              ),
                              itemCount: messages.length,
                              itemBuilder: (_, index) {
                                final realIndex =
                                    (messages.length - 1) - index;
                                final msg = messages[realIndex];
                                if ((msg['msg']?.toString() ?? '').isEmpty) {
                                  return const SizedBox.shrink();
                                }

                                final dateLabel =
                                    ChatDateSeparator.labelForIndex(
                                  messages,
                                  realIndex,
                                );

                                return Column(
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    if (dateLabel != null)
                                      ChatDateSeparator(dateLabel: dateLabel),
                                    MessageTile(
                                      message: msg,
                                      realIndex: realIndex,
                                      onReply: () {
                                        HapticFeedback.heavyImpact();
                                        setState(() => _replyIndex = realIndex);
                                      },
                                      child: MessageBubble(
                                        message: msg,
                                        currentUserName: _myName,
                                        isGroup: true,
                                        showSeenIndicator: false,
                                        onReply: () => setState(
                                          () => _replyIndex = realIndex,
                                        ),
                                        onDeleteForEveryone: () =>
                                            _deleteMessage(
                                          msg['conversation_id'],
                                        ),
                                        onDeleteForMe: () =>
                                            _deleteMessageForMe(
                                          msg['conversation_id'],
                                        ),
                                        onSaveImage: (url) async {
                                          await MediaService.instance
                                              .saveImageToGallery(url);
                                        },
                                      ),
                                    ),
                                  ],
                                );
                              },
                            ),
                    ),
                    TypingIndicator(isTyping: _otherUserTyping),
                    const SizedBox(height: 69),
                  ],
                ),
                Positioned(
                  bottom: 80,
                  right: 14,
                  child: IgnorePointer(
                    ignoring: !_showScrollToBottom,
                    child: AnimatedOpacity(
                      duration: const Duration(milliseconds: 180),
                      opacity: _showScrollToBottom ? 1.0 : 0.0,
                      child: AnimatedScale(
                        duration: const Duration(milliseconds: 180),
                        scale: _showScrollToBottom ? 1.0 : 0.85,
                        child: Material(
                          color: c.surface,
                          shape: CircleBorder(
                            side: BorderSide(color: c.border),
                          ),
                          elevation: 4,
                          child: InkWell(
                            customBorder: const CircleBorder(),
                            onTap: _scrollToBottom,
                            child: Padding(
                              padding: const EdgeInsets.all(9),
                              child: Icon(
                                Icons.keyboard_arrow_down_rounded,
                                size: 22,
                                color: c.textPrimary,
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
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
