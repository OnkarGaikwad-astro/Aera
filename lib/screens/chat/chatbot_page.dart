import 'dart:async';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/media_service.dart';
import 'package:aera/core/services/sound_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/widgets/chat/chat_date_separator.dart';
import 'package:aera/widgets/chat/chat_input_bar.dart';
import 'package:aera/widgets/chat/message_bubble.dart';
import 'package:aera/widgets/chat/typing_indicator.dart';
import 'package:aera/widgets/message_tile.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:image_picker/image_picker.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

class ChatbotPage extends StatefulWidget {
  final List<XFile> initialImages;
  final bool embedded;

  const ChatbotPage({
    super.key,
    this.initialImages = const [],
    this.embedded = false,
  });

  @override
  State<ChatbotPage> createState() => _ChatbotPageState();
}

class _ChatbotPageState extends State<ChatbotPage> with WidgetsBindingObserver {
  final TextEditingController _msgController = TextEditingController();
  final ScrollController _scrollController = ScrollController();
  late final String _myEmail;
  late final String _myName;
  late final String _chatId;

  RealtimeChannel? _messageChannel;
  Timer? _autoSyncTimer;

  bool _botTyping = false;
  bool _showScrollToBottom = false;
  final FocusNode _inputFocusNode = FocusNode();
  bool _selectionMode = false;
  final Set<String> _selectedIds = {};
  int? _replyIndex;
  int? _highlightedIndex;
  Timer? _highlightTimer;
  String _draftText = '';
  List<XFile> _selectedImages = [];

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _scrollController.addListener(_handleScroll);
    if (widget.initialImages.isNotEmpty) {
      _selectedImages = List<XFile>.from(widget.initialImages);
    }
    _myEmail = AuthService.instance.currentEmail ?? '';
    _myName = AuthService.instance.currentDisplayName;
    _chatId = MessageParser.buildChatId(_myEmail, 'chatbot');

    _initRealtime();
    _syncNewMessages();
    _autoSyncTimer = Timer.periodic(const Duration(seconds: 10), (_) {
      if (!mounted) return;
      _syncNewMessages();
      SyncQueueService.instance.flushQueue();
    });
  }

  void _initRealtime() {
    _messageChannel = Supabase.instance.client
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
  }

  void _handleRealtimeMessage(PostgresChangePayload payload) {
    if (payload.eventType == PostgresChangeEvent.delete) {
      AppState.instance.removeMessage(
        _chatId,
        payload.oldRecord['conversation_id'],
      );
      return;
    }

    final record = payload.newRecord;
    if (record.isEmpty) return;

    final mapped = chatApi.mapMessageRow(record, _myEmail);
    if (payload.eventType == PostgresChangeEvent.insert) {
      AppState.instance.appendMessage(_chatId, mapped);
      if (mapped['sender_id'] != _myEmail) {
        SoundService.instance.playReceive();
        if (mounted) {
          setState(() => _botTyping = false);
        }
      }
    } else if (payload.eventType == PostgresChangeEvent.update) {
      AppState.instance.updateMessage(_chatId, mapped);
    }
  }

  Future<void> _syncNewMessages() async {
    final lastTs = AppState.instance.getLastTimestamp(_chatId);
    await chatApi.syncNewMessages(_chatId, afterTimestamp: lastTs);
  }

  Future<void> _pickImages() async {
    final files = await MediaService.instance.pickMultipleImagesFromGallery();
    if (files.isNotEmpty && mounted) {
      setState(() => _selectedImages = [..._selectedImages, ...files]);
    }
  }

  Future<void> _handleSend() async {
    final text = _msgController.text.trim();
    if (text.isEmpty && _selectedImages.isEmpty) return;

    final images = List<XFile>.from(_selectedImages);
    final replyIdx = _replyIndex;
    final currentMessages = AppState.instance.getChatMessages(_chatId);

    _msgController.clear();
    setState(() {
      _draftText = '';
      _replyIndex = null;
      _selectedImages = [];
      _botTyping = true;
    });

    HapticFeedback.heavyImpact();
    SoundService.instance.playSendPop();

    if (images.isNotEmpty) {
      await SyncQueueService.instance.enqueueChatbotImages(
        chatId: _chatId,
        senderEmail: _myEmail,
        senderName: _myName,
        imagePaths: images.map((f) => f.path).toList(),
        caption: text,
      );
      return;
    }

    if (replyIdx != null && replyIdx < currentMessages.length) {
      final target = currentMessages[replyIdx];
      final senderName = (target['sender_name']?.toString() ?? '').isNotEmpty
          ? target['sender_name'].toString()
          : (target['sender_id']?.toString() ?? 'User');
      final targetRaw = target['msg']?.toString() ?? '';
      final quotedImg = MessageParser.parseImageMessage(
        targetRaw,
        type: target['type']?.toString(),
      );
      final original = MessageParser.extractDisplayPreview(
        targetRaw,
        type: target['type']?.toString(),
      );
      final encoded = MessageParser.encodeReplyMessage(
        senderName: senderName,
        originalMsg: targetRaw,
        replyText: text,
        replyToId: target['conversation_id']?.toString(),
      );
      await SyncQueueService.instance.enqueueChatbotMessage(
        chatId: _chatId,
        senderEmail: _myEmail,
        senderName: _myName,
        msg: encoded,
        type: 'reply',
        aiPrompt:
            '{ $original } in the curly bracket all text is from another person and i was replying it so based on that text answer me following question dont give other information $text',
        imageUrls: quotedImg != null ? [quotedImg.imageUrl] : const [],
      );
    } else {
      await SyncQueueService.instance.enqueueChatbotMessage(
        chatId: _chatId,
        senderEmail: _myEmail,
        senderName: _myName,
        msg: text,
        type: 'message',
        aiPrompt: text,
      );
    }
  }

  Future<void> _sendQuickPrompt(String prompt) async {
    _msgController.text = prompt;
    await _handleSend();
  }

  Future<void> _clearChat() async {
    final c = AppThemeColors.of(context);
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: c.surface,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(18),
          side: BorderSide(color: c.border),
        ),
        title: Text(
          'Clear Chat',
          style: GoogleFonts.josefinSans(
            fontWeight: FontWeight.w600,
            color: c.textPrimary,
          ),
        ),
        content: Text(
          'Clear all messages with Aurex AI?',
          style: GoogleFonts.josefinSans(color: c.textSecondary, fontSize: 14),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, false),
            child: Text(
              'Cancel',
              style: GoogleFonts.josefinSans(color: c.textSecondary),
            ),
          ),
          TextButton(
            onPressed: () => Navigator.pop(ctx, true),
            child: Text(
              'Clear',
              style: GoogleFonts.josefinSans(
                color: const Color(0xFFD96B6B),
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
    if (confirmed == true) {
      await SyncQueueService.instance.enqueueClearChat(chatId: _chatId);
    }
  }

  Future<void> _deleteMessage(dynamic convoId) async {
    HapticFeedback.heavyImpact();
    await SyncQueueService.instance.enqueueDeleteMessage(
      chatId: _chatId,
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
    final selectedIds = messages
        .map((m) => m['conversation_id'])
        .where((id) => id != null && _selectedIds.contains(id.toString()))
        .toList();
    if (selectedIds.isEmpty) return;

    final c = AppThemeColors.of(context);
    final count = selectedIds.length;
    final confirmed = await showDialog<bool>(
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
          'Selected messages will be permanently deleted.',
          style: GoogleFonts.josefinSans(color: c.textSecondary, fontSize: 14),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, false),
            child: Text(
              'Cancel',
              style: GoogleFonts.josefinSans(color: c.textSecondary),
            ),
          ),
          TextButton(
            onPressed: () => Navigator.pop(ctx, true),
            child: Text(
              'Delete',
              style: GoogleFonts.josefinSans(
                color: const Color(0xFFD96B6B),
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );

    if (confirmed != true) return;
    HapticFeedback.heavyImpact();
    _exitSelectionMode();
    await SyncQueueService.instance.enqueueBatchDeleteMessages(
      chatId: _chatId,
      convoIds: selectedIds,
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
    _autoSyncTimer?.cancel();
    _messageChannel?.unsubscribe();
    _scrollController.removeListener(_handleScroll);
    _scrollController.dispose();
    _msgController.dispose();
    _inputFocusNode.dispose();
    _highlightTimer?.cancel();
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
          resizeToAvoidBottomInset: true,
          appBar: _selectionMode
              ? AppBar(
                  leading: IconButton(
                    onPressed: _exitSelectionMode,
                    icon: const Icon(Icons.close_rounded, size: 22),
                  ),
                  backgroundColor: isDark ? kSentMessage : kLightAppBar,
                  foregroundColor: Colors.white,
                  elevation: 0,
                  scrolledUnderElevation: 0,
                  bottom: appBarDivider(context),
                  title: Text(
                    '${_selectedIds.length} selected',
                    style: GoogleFonts.josefinSans(
                      fontSize: 18,
                      fontWeight: FontWeight.w600,
                      color: Colors.white,
                    ),
                  ),
                  actions: [
                    IconButton(
                      tooltip: 'Select all',
                      onPressed: () => _selectAllMessages(
                        AppState.instance.getChatMessages(_chatId),
                      ),
                      icon: const Icon(Icons.select_all_rounded, size: 22),
                    ),
                    IconButton(
                      tooltip: 'Delete selected',
                      onPressed: _selectedIds.isEmpty
                          ? null
                          : () => _confirmDeleteSelected(
                                AppState.instance.getChatMessages(_chatId),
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
                    Navigator.pop(context);
                  },
                  icon: const Icon(Icons.arrow_back_ios_new_rounded, size: 20),
                ),
          leadingWidth: widget.embedded ? 12 : 36,
          backgroundColor: isDark ? kSentMessage : kLightAppBar,
          foregroundColor: Colors.white,
          elevation: 0,
          scrolledUnderElevation: 0,
          bottom: appBarDivider(context),
          title: Row(
            children: [
              Hero(
                tag: 'chatbot',
                child: Container(
                  decoration: BoxDecoration(
                    borderRadius: BorderRadius.circular(10),
                    color: Colors.white,
                  ),
                  height: 38,
                  width: 38,
                  padding: const EdgeInsets.all(3),
                  child: Image.asset('assets/images/ai.png', fit: BoxFit.cover),
                ),
              ),
              const SizedBox(width: 12),
              Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  Text(
                    'Aurex',
                    style: GoogleFonts.moiraiOne(
                      fontSize: 24,
                      letterSpacing: 4,
                      fontWeight: FontWeight.w500,
                      color: Colors.white,
                    ),
                  ),
                  AnimatedSwitcher(
                    duration: const Duration(milliseconds: 180),
                    child: _botTyping
                        ? const AppBarTypingText(
                            key: ValueKey('ai_typing'),
                            text: 'Thinking',
                          )
                        : Text(
                            'AI Assistant • Online',
                            key: const ValueKey('ai_status'),
                            style: GoogleFonts.spaceGrotesk(
                              fontSize: 11,
                              color: Colors.white70,
                              fontWeight: FontWeight.w500,
                            ),
                          ),
                  ),
                ],
              ),
            ],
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
                if (value == 'select') {
                  _enterSelectionMode();
                } else if (value == 'sync') {
                  await _syncNewMessages();
                  await SyncQueueService.instance.flushQueue();
                } else if (value == 'clear') {
                  await _clearChat();
                }
              },
              itemBuilder: (_) => [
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
                const PopupMenuDivider(height: 6),
                PopupMenuItem(
                  value: 'clear',
                  child: Row(
                    children: [
                      const Icon(
                        Icons.cleaning_services_outlined,
                        size: 18,
                        color: Color(0xFFD96B6B),
                      ),
                      const SizedBox(width: 10),
                      Text(
                        'Clear Chat',
                        style: GoogleFonts.josefinSans(
                          color: const Color(0xFFD96B6B),
                          fontWeight: FontWeight.w500,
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
                      child: messages.isEmpty
                          ? Center(
                              child: SingleChildScrollView(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 24,
                                ),
                                child: Column(
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    Container(
                                      width: 64,
                                      height: 64,
                                      padding: const EdgeInsets.all(10),
                                      decoration: BoxDecoration(
                                        color: Colors.white,
                                        borderRadius: BorderRadius.circular(18),
                                        border: Border.all(color: c.border),
                                      ),
                                      child: Image.asset(
                                        'assets/images/ai.png',
                                        fit: BoxFit.contain,
                                      ),
                                    ),
                                    const SizedBox(height: 14),
                                    Text(
                                      'Ask Aurex anything',
                                      style: GoogleFonts.josefinSans(
                                        fontSize: 18,
                                        fontWeight: FontWeight.w600,
                                        color: c.textPrimary,
                                      ),
                                    ),
                                    const SizedBox(height: 4),
                                    Text(
                                      'Try one of these to get started',
                                      style: GoogleFonts.josefinSans(
                                        fontSize: 13,
                                        color: c.textSecondary,
                                      ),
                                    ),
                                    const SizedBox(height: 16),
                                    Wrap(
                                      alignment: WrapAlignment.center,
                                      spacing: 8,
                                      runSpacing: 8,
                                      children: [
                                        for (final prompt in const [
                                          'Explain something cool',
                                          'Help me draft a message',
                                          'Give me 3 productivity tips',
                                          'Tell me a quick fun fact',
                                        ])
                                          ActionChip(
                                            backgroundColor: c.surface,
                                            side: BorderSide(color: c.border),
                                            shape: RoundedRectangleBorder(
                                              borderRadius:
                                                  BorderRadius.circular(18),
                                            ),
                                            label: Text(
                                              prompt,
                                              style: GoogleFonts.josefinSans(
                                                fontSize: 12.5,
                                                color: c.textPrimary,
                                              ),
                                            ),
                                            onPressed: () =>
                                                _sendQuickPrompt(prompt),
                                          ),
                                      ],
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
                                      enabled: !_selectionMode,
                                      onReply: () {
                                        HapticFeedback.selectionClick();
                                        setState(() => _replyIndex = realIndex);
                                        _inputFocusNode.requestFocus();
                                      },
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
                                          showSeenIndicator: false,
                                          canDeleteForMe: false,
                                          canSaveImage: false,
                                          highlightAurexBubble: false,
                                          selectionMode: _selectionMode,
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
                                          onReply: () {
                                            HapticFeedback.selectionClick();
                                            setState(
                                              () => _replyIndex = realIndex,
                                            );
                                            _inputFocusNode.requestFocus();
                                          },
                                          onTapQuoted: () {
                                            final parsed =
                                                MessageParser.parseReplyMessage(
                                              msg['msg']?.toString() ?? '',
                                            );
                                            int targetIdx = -1;
                                            if (parsed.replyToId != null &&
                                                parsed.replyToId!.isNotEmpty) {
                                              targetIdx = messages.indexWhere(
                                                (m) =>
                                                    m['conversation_id']
                                                        ?.toString() ==
                                                    parsed.replyToId,
                                              );
                                            }
                                            if (targetIdx == -1) return;
                                            HapticFeedback.selectionClick();
                                            if (_scrollController.hasClients) {
                                              final reverseIndex =
                                                  (messages.length - 1) -
                                                      targetIdx;
                                              final offset =
                                                  (reverseIndex * 74.0).clamp(
                                                0.0,
                                                _scrollController
                                                    .position.maxScrollExtent,
                                              );
                                              _scrollController.animateTo(
                                                offset,
                                                duration: const Duration(
                                                  milliseconds: 340,
                                                ),
                                                curve: Curves.easeOutCubic,
                                              );
                                            }
                                            _highlightTimer?.cancel();
                                            setState(
                                              () =>
                                                  _highlightedIndex = targetIdx,
                                            );
                                            _highlightTimer = Timer(
                                              const Duration(milliseconds: 950),
                                              () {
                                                if (mounted) {
                                                  setState(
                                                    () => _highlightedIndex =
                                                        null,
                                                  );
                                                }
                                              },
                                            );
                                          },
                                          onDeleteForEveryone: () =>
                                              _deleteMessage(
                                            msg['conversation_id'],
                                          ),
                                        ),
                                      ),
                                    ),
                                  ],
                                );
                              },
                            ),
                    ),
                    TypingIndicator(
                      isTyping: _botTyping,
                      label: 'Aurex is thinking',
                      avatarAsset: 'assets/images/ai.png',
                    ),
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
                    onRemoveImageAt: (index) {
                      setState(() {
                        final updated = List<XFile>.from(_selectedImages);
                        updated.removeAt(index);
                        _selectedImages = updated;
                      });
                    },
                    onAddMoreImages: _pickImages,
                    replyingToMessage:
                        _replyIndex != null && _replyIndex! < messages.length
                            ? messages[_replyIndex!]
                            : null,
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
                    hintText: 'Ask Aurex anything...',
                    showMediaAndMention: false,
                    onPickImage: _pickImages,
                    onChanged: (val) => setState(() => _draftText = val),
                    onSend: _handleSend,
                  ),
                ),
              ],
            );
          },
        ),
      ),
      ),
    );
  }
}
