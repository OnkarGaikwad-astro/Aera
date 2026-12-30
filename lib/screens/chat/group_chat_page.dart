import 'dart:async';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/call_service.dart';
import 'package:aera/core/services/media_service.dart';
import 'package:aera/core/services/notification_service.dart';
import 'package:aera/core/services/pinned_message_service.dart';
import 'package:aera/core/services/reaction_service.dart';
import 'package:aera/core/services/scheduled_message_service.dart';
import 'package:aera/core/services/sound_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/core/services/vault_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/screens/chat/live_type_page.dart';
import 'package:aera/screens/contacts/group_info_page.dart';
import 'package:aera/widgets/chat/chat_date_separator.dart';
import 'package:aera/widgets/chat/chat_input_bar.dart';
import 'package:aera/widgets/chat/message_bubble.dart';
import 'package:aera/widgets/chat/schedule_message_sheet.dart';
import 'package:aera/widgets/chat/semantic_search_sheet.dart';
import 'package:aera/widgets/chat/typing_indicator.dart';
import 'package:aera/widgets/chat/vault_mode_sheet.dart';
import 'package:aera/widgets/common/network_status_strip.dart';
import 'package:aera/widgets/common/wallpaper_background.dart';
import 'package:aera/widgets/message_tile.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:firebase_messaging/firebase_messaging.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:image_picker/image_picker.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

class GroupChatPage extends StatefulWidget {
  final String chatId;
  final List<XFile> initialImages;
  final bool embedded;

  const GroupChatPage({
    super.key,
    required this.chatId,
    this.initialImages = const [],
    this.embedded = false,
  });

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
  final Map<String, Timer> _typingExpiryTimers = {};
  final Map<String, String> _memberNames = {};
  final Map<String, String> _memberPics = {};
  bool _showScrollToBottom = false;
  final List<XFile> _selectedImages = [];
  final FocusNode _inputFocusNode = FocusNode();
  bool _selectionMode = false;
  final Set<String> _selectedIds = {};
  int? _replyIndex;
  int? _highlightedIndex;
  Timer? _highlightTimer;
  final Map<String, GlobalKey> _messageKeys = {};
  String _draftText = '';
  DateTime? _lastTypingSentAt;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _scrollController.addListener(_handleScroll);
    if (widget.initialImages.isNotEmpty) {
      _selectedImages.addAll(widget.initialImages);
    }
    _myEmail = AuthService.instance.currentEmail ?? '';
    _myName = AuthService.instance.currentDisplayName;
    NotificationService.instance.setActiveChat(widget.chatId);
    ReactionService.instance.subscribeChat(widget.chatId);
    PinnedMessageService.instance.subscribeChat(widget.chatId);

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
      if (members.isNotEmpty && members[0]['members'] is List) {
        final users = await chatApi.getUsersByIds(members[0]['members'] as List);
        if (!mounted) return;
        for (final u in users) {
          final uid = u['user_id']?.toString() ?? '';
          final name = u['name']?.toString() ?? '';
          final pic = u['profile_pic']?.toString() ?? '';
          if (uid.isNotEmpty && name.isNotEmpty) {
            _memberNames[uid] = name;
          }
          if (uid.isNotEmpty && pic.isNotEmpty) {
            _memberPics[uid] = pic;
          }
        }
        if (mounted) setState(() {});
      }
    } catch (_) {}
  }

  String? get _activeTypingUid {
    if (_typingExpiryTimers.isNotEmpty) {
      return _typingExpiryTimers.keys.first;
    }
    return null;
  }

  List<String> get _typingAvatarSources {
    if (_typingExpiryTimers.isNotEmpty) {
      return _typingExpiryTimers.keys.map((uid) {
        if (uid == 'Aurex' || uid == 'chatbot') {
          return 'asset:assets/images/ai.png';
        }
        return _memberPics[uid] ?? AppConstants.defaultAvatarUrl;
      }).toList();
    }
    return const [];
  }

  String? get _typingSummary {
    if (_typingExpiryTimers.length > 1) {
      return '${_typingExpiryTimers.length} people are typing';
    }
    final uid = _activeTypingUid;
    if (uid == null) return null;
    if (uid == 'Aurex' || uid == 'chatbot') {
      return 'Aurex is typing';
    }
    final name = _memberNames[uid] ?? uid.split('@').first;
    return '$name is typing';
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
            final uid = data['user_id']?.toString() ?? '';
            if (uid.isEmpty || uid == _myEmail || !mounted) return;
            _typingExpiryTimers[uid]?.cancel();
            if (data['is_typing'] == true) {
              _typingExpiryTimers[uid] = Timer(const Duration(seconds: 4), () {
                _typingExpiryTimers.remove(uid);
                if (mounted) setState(() {});
              });
            } else {
              _typingExpiryTimers.remove(uid);
            }
            setState(() {});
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

    if (!kIsWeb) {
      _fcmSub = FirebaseMessaging.onMessage.listen((_) {
        if (mounted) _syncNewMessages();
      });
    }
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
        final senderId = mapped['sender_id']?.toString() ?? '';
        _typingExpiryTimers.remove(senderId)?.cancel();
        if (senderId == 'chatbot' ||
            senderId == 'Aurex' ||
            mapped['sender_name']?.toString() == 'Aurex') {
          _typingExpiryTimers.remove('Aurex')?.cancel();
          AppState.instance.setChatTyping(widget.chatId, null);
        }
        if (mounted) setState(() {});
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
    final messages = AppState.instance.getChatMessages(widget.chatId);
    final unread = messages.where((msg) {
      if (msg['user_sent'] != 'no') return false;
      final seenMap = MessageParser.decodeSeenMap(msg['msg_seen']);
      return seenMap[_myEmail] == false;
    }).toList();

    // Update local state + Hive first in 0ms
    AppState.instance.markChatSeenLocally(widget.chatId, _myEmail);

    // Sync to Supabase in parallel
    unawaited(chatApi.markLastMsgSeen(widget.chatId));
    if (unread.isNotEmpty) {
      unawaited(
        Future.wait(
          unread.map(
            (msg) => chatApi.markMsgSeen(
              widget.chatId,
              msg['conversation_id'],
              msg['msg_seen'],
            ),
          ),
        ),
      );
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
        now.difference(_lastTypingSentAt!) > const Duration(milliseconds: 1500)) {
      _lastTypingSentAt = now;
      chatApi.setTypingStatus(widget.chatId, true);
    }

    _typingTimer?.cancel();
    _typingTimer = Timer(const Duration(milliseconds: 2200), () {
      _lastTypingSentAt = null;
      chatApi.setTypingStatus(widget.chatId, false);
    });
  }

  Future<void> _pickImages() async {
    HapticFeedback.selectionClick();
    final imgs = await MediaService.instance.pickMultipleImagesFromGallery();
    if (imgs.isNotEmpty && mounted) {
      setState(() => _selectedImages.addAll(imgs));
    }
  }

  Future<void> _handleSend() async {
    final text = _msgController.text.trim();
    final imageFiles = List<XFile>.from(_selectedImages);
    final replyIdx = _replyIndex;
    final currentMessages = AppState.instance.getChatMessages(widget.chatId);

    if (text.isEmpty && imageFiles.isEmpty) return;

    _typingTimer?.cancel();
    _lastTypingSentAt = null;
    chatApi.setTypingStatus(widget.chatId, false);

    _msgController.clear();
    setState(() {
      _draftText = '';
      _replyIndex = null;
      _selectedImages.clear();
    });

    HapticFeedback.heavyImpact();
    SoundService.instance.playSendPop();

    if (text.contains('@Aurex')) {
      _typingExpiryTimers['Aurex']?.cancel();
      _typingExpiryTimers['Aurex'] = Timer(const Duration(seconds: 10), () {
        _typingExpiryTimers.remove('Aurex');
        if (mounted) setState(() {});
      });
      AppState.instance.setChatTyping(widget.chatId, 'Aurex');
      setState(() {});
    }

    if (imageFiles.isNotEmpty) {
      final allPaths = imageFiles.map((f) => f.path).toList();
      for (int i = 0; i < imageFiles.length; i++) {
        await SyncQueueService.instance.enqueueGroupImage(
          chatId: widget.chatId,
          senderEmail: _myEmail,
          groupName: _groupName,
          imagePath: imageFiles[i].path,
          caption: i == 0 ? text : '',
          aiImagePaths: i == 0 && text.contains('@Aurex') ? allPaths : const [],
        );
      }
    } else if (replyIdx != null &&
        replyIdx < currentMessages.length &&
        text.isNotEmpty) {
      final target = currentMessages[replyIdx];
      final senderName = (target['sender_name']?.toString() ?? '').isNotEmpty
          ? target['sender_name'].toString()
          : (target['sender_id']?.toString() ?? 'User');
      final targetRaw = target['msg']?.toString() ?? '';
      final quotedImg = MessageParser.parseImageMessage(
        targetRaw,
        type: target['type']?.toString(),
      );
      final encoded = MessageParser.encodeReplyMessage(
        senderName: senderName,
        originalMsg: targetRaw,
        replyText: text,
        replyToId: target['conversation_id']?.toString(),
      );
      await SyncQueueService.instance.enqueueGroupMessage(
        chatId: widget.chatId,
        senderEmail: _myEmail,
        groupName: _groupName,
        msg: encoded,
        type: 'reply',
        aiPrompt: text.contains('@Aurex')
            ? '{ ${MessageParser.extractDisplayPreview(targetRaw, type: target['type']?.toString())} } in the curly bracket all text is from another person and i was replying it so based on that text answer me following question dont give other information $text'
            : null,
        imageUrls: quotedImg != null ? [quotedImg.imageUrl] : const [],
      );
    } else if (text.isNotEmpty) {
      final isVault = VaultService.instance.isEnabled(widget.chatId);
      final encodedText = isVault
          ? VaultService.instance.encrypt(widget.chatId, text)
          : text;
      await SyncQueueService.instance.enqueueGroupMessage(
        chatId: widget.chatId,
        senderEmail: _myEmail,
        groupName: _groupName,
        msg: encodedText,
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

  void _enterSelectionMode([dynamic initialConvoId]) {
    HapticFeedback.mediumImpact();
    setState(() {
      _selectionMode = true;
      _selectedIds.clear();
      if (initialConvoId != null) {
        _selectedIds.add(initialConvoId.toString());
      }
    });
  }

  void _exitSelectionMode() {
    setState(() {
      _selectionMode = false;
      _selectedIds.clear();
    });
  }

  void _toggleSelection(dynamic convoId) {
    if (convoId == null) return;
    final key = convoId.toString();
    HapticFeedback.selectionClick();
    setState(() {
      if (!_selectedIds.add(key)) {
        _selectedIds.remove(key);
        if (_selectedIds.isEmpty) {
          _selectionMode = false;
        }
      }
    });
  }

  void _selectAllMessages(List<Map<String, dynamic>> messages) {
    HapticFeedback.selectionClick();
    setState(() {
      _selectedIds
        ..clear()
        ..addAll(
          messages
              .map((m) => m['conversation_id'])
              .where((id) => id != null)
              .map((id) => id.toString()),
        );
    });
  }

  Future<void> _confirmDeleteSelected(
    List<Map<String, dynamic>> messages,
  ) async {
    if (_selectedIds.isEmpty) return;
    final selectedMsgs = messages
        .where(
          (m) =>
              m['conversation_id'] != null &&
              _selectedIds.contains(m['conversation_id'].toString()),
        )
        .toList();
    if (selectedMsgs.isEmpty) return;

    final allSentByMe = selectedMsgs.every((m) => m['user_sent'] == 'yes');
    final c = AppThemeColors.of(context);
    final count = selectedMsgs.length;

    final action = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: c.surface,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(18),
          side: BorderSide(color: c.border),
        ),
        title: Text(
          'Delete $count ${count == 1 ? 'message' : 'messages'}?',
          style: GoogleFonts.josefinSans(
            fontWeight: FontWeight.w600,
            color: c.textPrimary,
          ),
        ),
        content: Text(
          allSentByMe
              ? 'Choose whether to remove them only for you or for everyone.'
              : 'Selected messages will be removed from your view.',
          style: GoogleFonts.josefinSans(color: c.textSecondary, fontSize: 14),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, 'cancel'),
            child: Text(
              'Cancel',
              style: GoogleFonts.josefinSans(color: c.textSecondary),
            ),
          ),
          TextButton(
            onPressed: () => Navigator.pop(ctx, 'me'),
            child: Text(
              'Delete for me',
              style: GoogleFonts.josefinSans(
                color: c.isDark ? kPendingBubbleColor : kPrimaryVariant,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
          if (allSentByMe)
            TextButton(
              onPressed: () => Navigator.pop(ctx, 'everyone'),
              child: Text(
                'Delete for everyone',
                style: GoogleFonts.josefinSans(
                  color: const Color(0xFFD96B6B),
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
        ],
      ),
    );

    if (action != 'me' && action != 'everyone') return;
    HapticFeedback.heavyImpact();
    final idsToDelete = selectedMsgs.map((m) => m['conversation_id']).toList();
    _exitSelectionMode();

    if (action == 'everyone') {
      await SyncQueueService.instance.enqueueBatchDeleteMessages(
        chatId: widget.chatId,
        convoIds: idsToDelete,
      );
    } else {
      await SyncQueueService.instance.enqueueBatchDeleteMessagesForMe(
        chatId: widget.chatId,
        convoIds: idsToDelete,
      );
    }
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
    if (NotificationService.instance.activeChatId == widget.chatId) {
      NotificationService.instance.setActiveChat(null);
    }
    ReactionService.instance.unsubscribeChat(widget.chatId);
    PinnedMessageService.instance.unsubscribeChat(widget.chatId);
    WidgetsBinding.instance.removeObserver(this);
    _typingTimer?.cancel();
    for (final timer in _typingExpiryTimers.values) {
      timer.cancel();
    }
    _typingExpiryTimers.clear();
    _autoSyncTimer?.cancel();
    _fcmSub?.cancel();
    _messageChannel?.unsubscribe();
    _typingChannel?.unsubscribe();
    _scrollController.removeListener(_handleScroll);
    _scrollController.dispose();
    _msgController.dispose();
    _inputFocusNode.dispose();
    _highlightTimer?.cancel();
    chatApi.setTypingStatus(widget.chatId, false);
    super.dispose();
  }

  void _startReply(int index) {
    HapticFeedback.selectionClick();
    setState(() => _replyIndex = index);
    _inputFocusNode.requestFocus();
  }

  void _jumpToQuotedMessage(
    Map<String, dynamic> replyMsg,
    List<Map<String, dynamic>> messages,
  ) {
    final parsed = MessageParser.parseReplyMessage(
      replyMsg['msg']?.toString() ?? '',
    );
    int targetIdx = -1;
    if (parsed.replyToId != null && parsed.replyToId!.isNotEmpty) {
      targetIdx = messages.indexWhere(
        (m) => m['conversation_id']?.toString() == parsed.replyToId,
      );
    }
    if (targetIdx == -1 && parsed.quotedBody.isNotEmpty) {
      targetIdx = messages.lastIndexWhere((m) {
        final raw = m['msg']?.toString() ?? '';
        final preview = MessageParser.extractDisplayPreview(
          raw,
          type: m['type']?.toString(),
        );
        return raw == parsed.quotedBody || preview == parsed.quotedBody;
      });
    }
    if (targetIdx == -1) return;

    HapticFeedback.selectionClick();
    if (_scrollController.hasClients) {
      final reverseIndex = (messages.length - 1) - targetIdx;
      final estimatedOffset = (reverseIndex * 74.0).clamp(
        0.0,
        _scrollController.position.maxScrollExtent,
      );
      _scrollController.animateTo(
        estimatedOffset,
        duration: const Duration(milliseconds: 340),
        curve: Curves.easeOutCubic,
      );
    }
    _highlightTimer?.cancel();
    setState(() => _highlightedIndex = targetIdx);
    _highlightTimer = Timer(const Duration(milliseconds: 1200), () {
      if (mounted) setState(() => _highlightedIndex = null);
    });
  }

  void _jumpToMessageById(String id) {
    final messages = AppState.instance.getChatMessages(widget.chatId);
    final targetIdx = messages.indexWhere(
      (m) => m['conversation_id']?.toString() == id,
    );
    if (targetIdx == -1) return;

    HapticFeedback.selectionClick();
    final key = _messageKeys[id];
    if (key?.currentContext != null) {
      Scrollable.ensureVisible(
        key!.currentContext!,
        alignment: 0.45,
        duration: const Duration(milliseconds: 300),
        curve: Curves.easeOutCubic,
      );
    } else if (_scrollController.hasClients) {
      final reverseIndex = (messages.length - 1) - targetIdx;
      final estimatedOffset = (reverseIndex * 74.0).clamp(
        0.0,
        _scrollController.position.maxScrollExtent,
      );
      _scrollController
          .animateTo(
            estimatedOffset,
            duration: const Duration(milliseconds: 320),
            curve: Curves.easeOutCubic,
          )
          .whenComplete(() {
        if (!mounted) return;
        WidgetsBinding.instance.addPostFrameCallback((_) {
          final ctx = _messageKeys[id]?.currentContext;
          if (ctx != null && mounted) {
            Scrollable.ensureVisible(
              ctx,
              alignment: 0.45,
              duration: const Duration(milliseconds: 220),
              curve: Curves.easeOutCubic,
            );
          }
        });
      });
    }

    _highlightTimer?.cancel();
    setState(() => _highlightedIndex = targetIdx);
    _highlightTimer = Timer(const Duration(milliseconds: 1200), () {
      if (mounted) setState(() => _highlightedIndex = null);
    });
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

    return PopScope(
      canPop: !_selectionMode,
      onPopInvokedWithResult: (didPop, _) {
        if (!didPop && _selectionMode) {
          _exitSelectionMode();
        }
      },
      child: GestureDetector(
        onTap: () => FocusScope.of(context).unfocus(),
        child: Scaffold(
          extendBodyBehindAppBar: true,
          resizeToAvoidBottomInset: true,
          appBar: _selectionMode
              ? AppBar(
                  leading: IconButton(
                    onPressed: _exitSelectionMode,
                    icon: const Icon(Icons.close_rounded, size: 22),
                  ),
                  backgroundColor:
                      isDark ? kSentMessage : const Color(0xFFF5EFE4),
                  foregroundColor:
                      isDark ? Colors.white : const Color(0xFF231A13),
                  elevation: 0,
                  scrolledUnderElevation: 0,
                  bottom: appBarDivider(context),
                  title: Text(
                    '${_selectedIds.length} selected',
                    style: GoogleFonts.josefinSans(
                      fontSize: 18,
                      fontWeight: FontWeight.w600,
                      color: isDark ? Colors.white : const Color(0xFF231A13),
                    ),
                  ),
                  actions: [
                    IconButton(
                      tooltip: 'Select all',
                      onPressed: () => _selectAllMessages(
                        AppState.instance.getChatMessages(widget.chatId),
                      ),
                      icon: const Icon(Icons.select_all_rounded, size: 22),
                    ),
                    IconButton(
                      tooltip: 'Delete selected',
                      onPressed: _selectedIds.isEmpty
                          ? null
                          : () => _confirmDeleteSelected(
                                AppState.instance
                                    .getChatMessages(widget.chatId),
                              ),
                      icon: const Icon(Icons.delete_outline_rounded, size: 22),
                    ),
                  ],
                )
              : AppBar(
          automaticallyImplyLeading: !widget.embedded,
          leading: widget.embedded
              ? null
              : IconButton(
                  onPressed: () {
                    HapticFeedback.selectionClick();
                    _refreshContacts();
                    Navigator.pop(context);
                  },
                  icon: Icon(
                    Icons.arrow_back_ios_new_rounded,
                    size: 19,
                    color: (isDark ||
                            AppState.instance
                                .getEffectiveChatBackground(widget.chatId)
                                .isNotEmpty)
                        ? Colors.white
                        : const Color(0xFF231A13),
                    shadows: AppState.instance
                            .getEffectiveChatBackground(widget.chatId)
                            .isNotEmpty
                        ? const [
                            Shadow(
                              color: Color(0x88000000),
                              blurRadius: 8,
                            ),
                          ]
                        : null,
                  ),
                ),
          leadingWidth: widget.embedded ? 12 : 42,
          titleSpacing: widget.embedded ? 8 : 0,
          backgroundColor: Colors.transparent,
          foregroundColor: (isDark ||
                  AppState.instance
                      .getEffectiveChatBackground(widget.chatId)
                      .isNotEmpty)
              ? Colors.white
              : const Color(0xFF231A13),
          elevation: 0,
          scrolledUnderElevation: 0,
          flexibleSpace: ValueListenableBuilder<Map<String, String>>(
            valueListenable: AppState.instance.chatBackgrounds,
            builder: (_, _, _) {
              final hasWall = AppState.instance
                  .getEffectiveChatBackground(widget.chatId)
                  .isNotEmpty;
              if (!hasWall) {
                return Container(
                  decoration: BoxDecoration(
                    gradient: LinearGradient(
                      begin: Alignment.topCenter,
                      end: Alignment.bottomCenter,
                      stops: const [0.0, 0.72, 1.0],
                      colors: isDark
                          ? [
                              kBackground.withValues(alpha: 0.94),
                              kBackground.withValues(alpha: 0.76),
                              kBackground.withValues(alpha: 0.0),
                            ]
                          : [
                              kLightBackground.withValues(alpha: 0.96),
                              kLightBackground.withValues(alpha: 0.78),
                              kLightBackground.withValues(alpha: 0.0),
                            ],
                    ),
                  ),
                );
              }
              return IgnorePointer(
                child: OverflowBox(
                  alignment: Alignment.topCenter,
                  maxHeight:
                      MediaQuery.paddingOf(context).top + kToolbarHeight + 28,
                  child: SizedBox(
                    width: double.infinity,
                    height:
                        MediaQuery.paddingOf(context).top + kToolbarHeight + 28,
                    child: DecoratedBox(
                      decoration: BoxDecoration(
                        gradient: LinearGradient(
                          begin: Alignment.topCenter,
                          end: Alignment.bottomCenter,
                          stops: const [0.0, 0.42, 0.74, 1.0],
                          colors: [
                            Colors.black.withValues(alpha: 0.56),
                            Colors.black.withValues(alpha: 0.30),
                            Colors.black.withValues(alpha: 0.08),
                            Colors.transparent,
                          ],
                        ),
                      ),
                    ),
                  ),
                ),
              );
            },
          ),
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
                          Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Flexible(
                                child: Text(
                                  name,
                                  overflow: TextOverflow.ellipsis,
                                  style: GoogleFonts.josefinSans(
                                    fontWeight: FontWeight.w500,
                                    fontSize: 18.5,
                                    color: (isDark ||
                                            AppState.instance
                                                .getEffectiveChatBackground(
                                                    widget.chatId)
                                                .isNotEmpty)
                                        ? Colors.white
                                        : const Color(0xFF231A13),
                                    shadows: AppState.instance
                                            .getEffectiveChatBackground(
                                                widget.chatId)
                                            .isNotEmpty
                                        ? const [
                                            Shadow(
                                              color: Color(0x88000000),
                                              blurRadius: 8,
                                            ),
                                          ]
                                        : null,
                                  ),
                                ),
                              ),
                              ValueListenableBuilder<Map<String, String>>(
                                valueListenable: VaultService.instance.chatKeys,
                                builder: (_, _, _) {
                                  if (!VaultService.instance
                                      .isEnabled(widget.chatId)) {
                                    return const SizedBox.shrink();
                                  }
                                  return GestureDetector(
                                    onTap: () => showVaultModeSheet(
                                      context,
                                      chatId: widget.chatId,
                                    ),
                                    child: Padding(
                                      padding: const EdgeInsets.only(left: 5),
                                      child: Icon(
                                        Icons.shield_outlined,
                                        size: 14,
                                        color: isDark
                                            ? Colors.white
                                                .withValues(alpha: 0.78)
                                            : const Color(0xFF6B5847),
                                      ),
                                    ),
                                  );
                                },
                              ),
                            ],
                          ),
                          AnimatedSwitcher(
                            duration: const Duration(milliseconds: 180),
                            child: _typingExpiryTimers.isNotEmpty
                                ? AppBarTypingText(
                                    key: const ValueKey('grp_typing'),
                                    text: _typingSummary ?? 'Someone is typing',
                                  )
                                : Text(
                                    _memberCount > 0
                                        ? '$_memberCount member${_memberCount == 1 ? '' : 's'} • Tap for info'
                                        : 'Tap for group info',
                                    key: const ValueKey('grp_status'),
                                    overflow: TextOverflow.ellipsis,
                                    style: GoogleFonts.spaceGrotesk(
                                      fontSize: 11,
                                      color: isDark
                                          ? Colors.white70
                                          : const Color(0xFF6B5847),
                                      fontWeight: FontWeight.w500,
                                    ),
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
            IconButton(
              tooltip: 'Live Type & Draw',
              onPressed: () {
                final grp =
                    AppState.instance.findContactByChatId(widget.chatId);
                final grpName = grp?['name']?.toString() ?? _groupName;
                final grpPic = grp?['profile_pic']?.toString() ??
                    AppConstants.defaultAvatarUrl;
                Navigator.push(
                  context,
                  MaterialPageRoute(
                    builder: (_) => LiveTypePage(
                      chatId: widget.chatId,
                      title: grpName,
                      avatarUrl: grpPic,
                      isGroup: true,
                    ),
                  ),
                );
              },
              icon: const Icon(Icons.draw_outlined, size: 20.5),
            ),
            IconButton(
              tooltip: 'Group Voice Call',
              onPressed: () async {
                HapticFeedback.selectionClick();
                final contact =
                    AppState.instance.findContactByChatId(widget.chatId);
                final grpName =
                    contact?['name']?.toString() ?? _groupName;
                final grpPic = contact?['profile_pic']?.toString() ??
                    AppConstants.defaultAvatarUrl;
                final rawMembers = contact?['members'] as List? ?? const [];
                final members = rawMembers.map((e) => e.toString()).toList();
                final messenger = ScaffoldMessenger.of(context);
                final ok = await CallService.instance.startGroupCall(
                  chatId: widget.chatId,
                  groupName: grpName,
                  groupAvatarUrl: grpPic,
                  memberEmails: members,
                );
                if (!ok && mounted) {
                  messenger.showSnackBar(
                    const SnackBar(
                      content: Text(
                        'Could not start group call. Check microphone permission.',
                      ),
                    ),
                  );
                }
              },
              icon: const Icon(Icons.phone_outlined, size: 21),
            ),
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
                if (value == 'search') {
                  showSemanticSearchSheet(
                    context,
                    chatId: widget.chatId,
                    onSelectMessageId: _jumpToMessageById,
                  );
                } else if (value == 'select') {
                  _enterSelectionMode();
                } else if (value == 'vault') {
                  showVaultModeSheet(context, chatId: widget.chatId);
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
                  value: 'search',
                  child: Row(
                    children: [
                      Icon(
                        Icons.auto_awesome_rounded,
                        size: 18,
                        color: c.textPrimary,
                      ),
                      const SizedBox(width: 10),
                      Text(
                        'Semantic Search',
                        style: GoogleFonts.josefinSans(
                          color: c.textPrimary,
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                    ],
                  ),
                ),
                PopupMenuItem(
                  value: 'vault',
                  child: Row(
                    children: [
                      Icon(
                        VaultService.instance.isEnabled(widget.chatId)
                            ? Icons.lock_rounded
                            : Icons.lock_open_rounded,
                        size: 18,
                        color: VaultService.instance.isEnabled(widget.chatId)
                            ? kAccent
                            : c.textPrimary,
                      ),
                      const SizedBox(width: 10),
                      Text(
                        VaultService.instance.isEnabled(widget.chatId)
                            ? 'Vault Mode (On)'
                            : 'Vault Mode (E2EE)',
                        style: GoogleFonts.josefinSans(
                          color: c.textPrimary,
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                    ],
                  ),
                ),
                PopupMenuItem(
                  value: 'select',
                  child: Row(
                    children: [
                      Icon(
                        Icons.checklist_rounded,
                        size: 18,
                        color: c.textPrimary,
                      ),
                      const SizedBox(width: 10),
                      Text(
                        'Select Messages',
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
        body: ValueListenableBuilder<Map<String, String>>(
          valueListenable: AppState.instance.chatBackgrounds,
          builder: (_, _, _) => WallpaperBackground(
            value: AppState.instance.getEffectiveChatBackground(widget.chatId),
            scrimOpacity: 0.42,
            child: ValueListenableBuilder<Map<String, dynamic>>(
          valueListenable: AppState.instance.allChats,
          builder: (_, _, _) {
            final messages = AppState.instance.getChatMessages(widget.chatId);

            return Stack(
              children: [
                Column(
                  children: [
                    SizedBox(
                      height:
                          MediaQuery.paddingOf(context).top + kToolbarHeight,
                    ),
                    const NetworkStatusStrip(),
                    ValueListenableBuilder<Map<String, Map<String, dynamic>>>(
                      valueListenable:
                          PinnedMessageService.instance.pinnedByChat,
                      builder: (_, _, _) {
                        final pin = PinnedMessageService.instance
                            .forChat(widget.chatId);
                        if (pin == null) return const SizedBox.shrink();
                        final pinMsgId = pin['msg_id']?.toString() ?? '';
                        final preview = pin['preview']?.toString() ?? '';
                        final sender = pin['sender_name']?.toString() ?? '';
                        final accent = c.isDark ? kAccent : kLightAppBar;
                        return InkWell(
                          onTap: () => _jumpToMessageById(pinMsgId),
                          child: Container(
                            width: double.infinity,
                            padding: const EdgeInsets.symmetric(
                              horizontal: 14,
                              vertical: 7,
                            ),
                            decoration: BoxDecoration(
                              color: c.isDark
                                  ? (c.isAmoled
                                      ? const Color(0xFF0E0E0E)
                                      : const Color(0xFF132240))
                                  : const Color(0xFFE6D9C6),
                              border: Border(
                                bottom: BorderSide(
                                  color: c.divider,
                                  width: 0.7,
                                ),
                              ),
                            ),
                            child: Row(
                              children: [
                                Icon(
                                  Icons.push_pin_rounded,
                                  size: 14,
                                  color: accent,
                                ),
                                const SizedBox(width: 8),
                                Expanded(
                                  child: Text(
                                    sender.isNotEmpty
                                        ? '$sender: $preview'
                                        : preview,
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: GoogleFonts.exo2(
                                      fontSize: 12,
                                      color: c.textPrimary,
                                      fontWeight: FontWeight.w500,
                                    ),
                                  ),
                                ),
                                IconButton(
                                  padding: EdgeInsets.zero,
                                  constraints: const BoxConstraints(
                                    minWidth: 26,
                                    minHeight: 26,
                                  ),
                                  onPressed: () => PinnedMessageService.instance
                                      .unpinMessage(widget.chatId),
                                  icon: Icon(
                                    Icons.close_rounded,
                                    size: 15,
                                    color: c.textSecondary,
                                  ),
                                ),
                              ],
                            ),
                          ),
                        );
                      },
                    ),
                    ValueListenableBuilder<List<Map<String, dynamic>>>(
                      valueListenable: ScheduledMessageService.instance.items,
                      builder: (_, _, _) {
                        final sched = ScheduledMessageService.instance
                            .forChat(widget.chatId);
                        if (sched.isEmpty) return const SizedBox.shrink();
                        final firstMs =
                            (sched.first['scheduled_at_ms'] as num?)?.toInt() ??
                                0;
                        final createdMs =
                            (sched.first['created_at_ms'] as num?)?.toInt() ??
                                0;
                        final nowMs = DateTime.now().millisecondsSinceEpoch;
                        final totalMs =
                            (firstMs - createdMs).clamp(1000, 86400 * 30 * 1000);
                        final startProgress = createdMs > 0
                            ? ((nowMs - createdMs) / totalMs).clamp(0.0, 1.0)
                            : 0.0;
                        final remainingMs = (firstMs - nowMs).clamp(0, totalMs);
                        final bannerAccent = c.isDark ? kAccent : kLightAppBar;

                        return InkWell(
                          onTap: () => showScheduledMessagesListSheet(
                            context,
                            chatId: widget.chatId,
                          ),
                          child: Container(
                            width: double.infinity,
                            padding: const EdgeInsets.symmetric(
                              horizontal: 14,
                              vertical: 7,
                            ),
                            decoration: BoxDecoration(
                              color: c.isDark
                                  ? (c.isAmoled
                                      ? const Color(0xFF0E0E0E)
                                      : const Color(0xFF132240))
                                  : const Color(0xFFE6D9C6),
                              border: Border(
                                bottom: BorderSide(
                                  color: c.divider,
                                  width: 0.7,
                                ),
                              ),
                            ),
                            child: Row(
                              children: [
                                SizedBox(
                                  width: 20,
                                  height: 20,
                                  child: Stack(
                                    alignment: Alignment.center,
                                    children: [
                                      TweenAnimationBuilder<double>(
                                        key: ValueKey(
                                          'sched_ring_${sched.first['id']}',
                                        ),
                                        tween: Tween<double>(
                                          begin: startProgress,
                                          end: 1.0,
                                        ),
                                        duration: Duration(
                                          milliseconds: remainingMs,
                                        ),
                                        builder: (_, value, _) =>
                                            CircularProgressIndicator(
                                          value:
                                              remainingMs <= 0 ? null : value,
                                          strokeWidth: 2.2,
                                          strokeCap: StrokeCap.round,
                                          backgroundColor: bannerAccent
                                              .withValues(alpha: 0.20),
                                          valueColor:
                                              AlwaysStoppedAnimation<Color>(
                                            bannerAccent,
                                          ),
                                        ),
                                      ),
                                      Icon(
                                        Icons.schedule_rounded,
                                        size: 9.5,
                                        color: bannerAccent,
                                      ),
                                    ],
                                  ),
                                ),
                                const SizedBox(width: 9),
                                Expanded(
                                  child: Text(
                                    '${sched.length} scheduled • ${remainingMs <= 0 ? 'Sending…' : ScheduledMessageService.formatClockTime(firstMs)}',
                                    style: GoogleFonts.exo2(
                                      fontSize: 12,
                                      color: c.textPrimary,
                                      fontWeight: FontWeight.w500,
                                    ),
                                  ),
                                ),
                                Text(
                                  'Manage',
                                  style: GoogleFonts.exo2(
                                    fontSize: 12,
                                    color: bannerAccent,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                              ],
                            ),
                          ),
                        );
                      },
                    ),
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

                                final groupingOn =
                                    AppState.instance.smartBubbleGrouping.value;
                                String senderKey(Map<String, dynamic> m) =>
                                    m['user_sent'] == 'yes'
                                        ? '__me__'
                                        : (m['sender_id']?.toString() ??
                                            m['sender_name']?.toString() ??
                                            '__other__');
                                final curKey = senderKey(msg);
                                final samePrev = groupingOn &&
                                    dateLabel == null &&
                                    realIndex > 0 &&
                                    senderKey(messages[realIndex - 1]) ==
                                        curKey;
                                final sameNext = groupingOn &&
                                    realIndex < messages.length - 1 &&
                                    ChatDateSeparator.labelForIndex(
                                          messages,
                                          realIndex + 1,
                                        ) ==
                                        null &&
                                    senderKey(messages[realIndex + 1]) ==
                                        curKey;

                                final msgId =
                                    msg['conversation_id']?.toString() ?? '';
                                final itemKey = msgId.isNotEmpty
                                    ? _messageKeys.putIfAbsent(
                                        msgId,
                                        () => GlobalKey(),
                                      )
                                    : null;

                                return Column(
                                  key: itemKey,
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    if (dateLabel != null)
                                      ChatDateSeparator(dateLabel: dateLabel),
                                    MessageTile(
                                      message: msg,
                                      realIndex: realIndex,
                                      enabled: !_selectionMode,
                                      onReply: () => _startReply(realIndex),
                                      child: AnimatedContainer(
                                        duration:
                                            const Duration(milliseconds: 240),
                                        color: _highlightedIndex == realIndex
                                            ? (isDark
                                                ? kPendingBubbleColor
                                                    .withValues(alpha: 0.16)
                                                : kPrimaryVariant
                                                    .withValues(alpha: 0.1))
                                            : Colors.transparent,
                                        child: MessageBubble(
                                          message: msg,
                                          currentUserName: _myName,
                                          isGroup: true,
                                          showSeenIndicator: false,
                                          selectionMode: _selectionMode,
                                          samePrevSender: samePrev,
                                          sameNextSender: sameNext,
                                          isSelected: msg['conversation_id'] !=
                                                  null &&
                                              _selectedIds.contains(
                                                msg['conversation_id']
                                                    .toString(),
                                              ),
                                          onToggleSelect: () => _toggleSelection(
                                            msg['conversation_id'],
                                          ),
                                          onSelect: () => _enterSelectionMode(
                                            msg['conversation_id'],
                                          ),
                                          onReply: () => _startReply(realIndex),
                                          onTapQuoted: () =>
                                              _jumpToQuotedMessage(
                                            msg,
                                            messages,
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
                                    ),
                                  ],
                                );
                              },
                            ),
                    ),
                    TypingIndicator(
                      isTyping: _typingExpiryTimers.isNotEmpty,
                      label: _typingSummary,
                      avatarSources: _typingAvatarSources,
                    ),
                    ScheduledMessagesInChat(chatId: widget.chatId),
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
                    selectedImages: _selectedImages,
                    replyingToMessage:
                        _replyIndex != null && _replyIndex! < messages.length
                            ? messages[_replyIndex!]
                            : null,
                    onClearImage: () => setState(() => _selectedImages.clear()),
                    onRemoveImageAt: (idx) =>
                        setState(() => _selectedImages.removeAt(idx)),
                    onAddMoreImages: _pickImages,
                    onCancelReply: () => setState(() => _replyIndex = null),
                  ),
                ),
                Positioned(
                  bottom: 0,
                  left: 0,
                  right: 0,
                  child: ChatInputBar(
                    controller: _msgController,
                    focusNode: _inputFocusNode,
                    hintText: 'Send across galaxy . . .',
                    onChanged: _onTypingChanged,
                    onSend: _handleSend,
                    onSendVoiceNote: (bytes, ext, dur, wf) async {
                      final url = await chatApi.uploadAudioBytes(
                        bytes,
                        extension: ext,
                      );
                      final encoded = MessageParser.encodeVoiceMessage(
                        url,
                        dur,
                        waveform: wf,
                      );
                      SoundService.instance.playSendPop();
                      await SyncQueueService.instance.enqueueGroupMessage(
                        chatId: widget.chatId,
                        senderEmail: _myEmail,
                        groupName: _groupName,
                        msg: encoded,
                        type: 'audio',
                      );
                    },
                    onLongPressSend: () {
                      final draft = _msgController.text.trim();
                      if (draft.isEmpty) {
                        ScaffoldMessenger.of(context).showSnackBar(
                          const SnackBar(
                            content: Text('Type a message first to schedule it'),
                            duration: Duration(seconds: 2),
                          ),
                        );
                        return;
                      }
                      showScheduleMessageSheet(
                        context,
                        messageText: draft,
                        onSchedule: (when) async {
                          final messenger = ScaffoldMessenger.of(context);
                          _msgController.clear();
                          setState(() => _draftText = '');
                          await ScheduledMessageService.instance
                              .scheduleMessage(
                            chatId: widget.chatId,
                            senderEmail: _myEmail,
                            groupName: _groupName,
                            isGroup: true,
                            msg: draft,
                            scheduledAt: when,
                          );
                          if (!mounted) return;
                          messenger.showSnackBar(
                            SnackBar(
                              content: Text(
                                'Scheduled: ${ScheduledMessageService.formatWhen(when.millisecondsSinceEpoch)}',
                              ),
                              duration: const Duration(seconds: 2),
                            ),
                          );
                        },
                      );
                    },
                    onPickImage: _pickImages,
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
        ),
      ),
      ),
    );
  }
}
