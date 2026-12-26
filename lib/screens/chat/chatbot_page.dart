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
import 'package:aera/widgets/common/wallpaper_background.dart';
import 'package:aera/widgets/common/wallpaper_picker_sheet.dart';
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

  String get _customChatbotBg =>
      AppState.instance.chatBackgrounds.value['__chatbot__'] ?? '';

  void _showAurexInfoSheet() {
    HapticFeedback.selectionClick();
    final c = AppThemeColors.of(context);
    final isDark = c.isDark;
    final accent = isDark ? kAccent : const Color(0xFFB5935A);
    final msgCount = AppState.instance.getChatMessages(_chatId).length;
    final memOn = AppState.instance.aiContextEnabled.value;
    final memDepth = AppState.instance.aiContextDepth.value;
    final hasCustomBg = _customChatbotBg.isNotEmpty;

    showModalBottomSheet<void>(
      context: context,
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
              Container(
                width: 64,
                height: 64,
                padding: const EdgeInsets.all(10),
                decoration: BoxDecoration(
                  color: Colors.white,
                  borderRadius: BorderRadius.circular(18),
                  border: Border.all(
                    color: accent.withValues(alpha: 0.8),
                    width: 1.5,
                  ),
                  boxShadow: [
                    BoxShadow(
                      color: accent.withValues(alpha: 0.24),
                      blurRadius: 18,
                      offset: const Offset(0, 6),
                    ),
                  ],
                ),
                child: Image.asset(
                  'assets/images/ai.png',
                  fit: BoxFit.contain,
                ),
              ),
              const SizedBox(height: 12),
              Text(
                'Aurex !',
                style: GoogleFonts.moiraiOne(
                  fontSize: 26,
                  letterSpacing: 3.5,
                  fontWeight: FontWeight.w700,
                  color: c.textPrimary,
                ),
              ),
              const SizedBox(height: 3),
              Text(
                'Built by Astro • Powered by Gemini 2.5 Flash',
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 12,
                  color: c.textSecondary,
                ),
              ),
              const SizedBox(height: 18),
              Row(
                children: [
                  Expanded(
                    child: Container(
                      padding: const EdgeInsets.symmetric(vertical: 12),
                      decoration: BoxDecoration(
                        color: c.inputBg,
                        borderRadius: BorderRadius.circular(14),
                        border: Border.all(color: c.border, width: 0.8),
                      ),
                      child: Column(
                        children: [
                          Text(
                            '$msgCount',
                            style: GoogleFonts.spaceGrotesk(
                              fontSize: 17,
                              fontWeight: FontWeight.w700,
                              color: c.textPrimary,
                            ),
                          ),
                          const SizedBox(height: 2),
                          Text(
                            'Messages',
                            style: GoogleFonts.josefinSans(
                              fontSize: 11.5,
                              color: c.textSecondary,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Container(
                      padding: const EdgeInsets.symmetric(vertical: 12),
                      decoration: BoxDecoration(
                        color: c.inputBg,
                        borderRadius: BorderRadius.circular(14),
                        border: Border.all(color: c.border, width: 0.8),
                      ),
                      child: Column(
                        children: [
                          Text(
                            memOn ? '$memDepth msgs' : 'Off',
                            style: GoogleFonts.spaceGrotesk(
                              fontSize: 17,
                              fontWeight: FontWeight.w700,
                              color: c.textPrimary,
                            ),
                          ),
                          const SizedBox(height: 2),
                          Text(
                            'Memory',
                            style: GoogleFonts.josefinSans(
                              fontSize: 11.5,
                              color: c.textSecondary,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Container(
                      padding: const EdgeInsets.symmetric(vertical: 12),
                      decoration: BoxDecoration(
                        color: c.inputBg,
                        borderRadius: BorderRadius.circular(14),
                        border: Border.all(color: c.border, width: 0.8),
                      ),
                      child: Column(
                        children: [
                          Icon(
                            Icons.remove_red_eye_outlined,
                            size: 19,
                            color: accent,
                          ),
                          const SizedBox(height: 3),
                          Text(
                            'Vision',
                            style: GoogleFonts.josefinSans(
                              fontSize: 11.5,
                              color: c.textSecondary,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 16),
              Row(
                children: [
                  Expanded(
                    child: ElevatedButton.icon(
                      onPressed: () {
                        Navigator.pop(sheetCtx);
                        showWallpaperPickerSheet(
                          context,
                          title: 'Aurex Wallpaper',
                          currentValue: _customChatbotBg,
                          onSelected: (val) => AppState.instance
                              .setChatBackground('__chatbot__', val),
                        );
                      },
                      style: ElevatedButton.styleFrom(
                        backgroundColor: c.buttonBg,
                        foregroundColor: c.buttonFg,
                        elevation: 0,
                        padding: const EdgeInsets.symmetric(vertical: 12),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(14),
                        ),
                      ),
                      icon: const Icon(Icons.wallpaper_rounded, size: 18),
                      label: Text(
                        'Wallpaper',
                        style: GoogleFonts.josefinSans(
                          fontWeight: FontWeight.w600,
                          fontSize: 14,
                        ),
                      ),
                    ),
                  ),
                  if (hasCustomBg) ...[
                    const SizedBox(width: 10),
                    Expanded(
                      child: OutlinedButton.icon(
                        onPressed: () {
                          AppState.instance
                              .setChatBackground('__chatbot__', '');
                          Navigator.pop(sheetCtx);
                        },
                        style: OutlinedButton.styleFrom(
                          foregroundColor: c.textPrimary,
                          side: BorderSide(color: c.border),
                          padding: const EdgeInsets.symmetric(vertical: 12),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(14),
                          ),
                        ),
                        icon: const Icon(Icons.auto_awesome_outlined, size: 17),
                        label: Text(
                          'Glow Canvas',
                          style: GoogleFonts.josefinSans(
                            fontWeight: FontWeight.w600,
                            fontSize: 14,
                          ),
                        ),
                      ),
                    ),
                  ],
                ],
              ),
            ],
          ),
        ),
      ),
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
          centerTitle: true,
          leadingWidth: widget.embedded ? 58 : 92,
          leading: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              if (!widget.embedded)
                IconButton(
                  padding: EdgeInsets.zero,
                  constraints: const BoxConstraints(minWidth: 38, minHeight: 38),
                  onPressed: () {
                    HapticFeedback.selectionClick();
                    Navigator.pop(context);
                  },
                  icon: Icon(
                    Icons.arrow_back_ios_new_rounded,
                    size: 19,
                    color: (isDark || _customChatbotBg.isNotEmpty)
                        ? Colors.white
                        : const Color(0xFF231A13),
                    shadows: _customChatbotBg.isNotEmpty
                        ? const [
                            Shadow(color: Color(0xAA000000), blurRadius: 8),
                          ]
                        : null,
                  ),
                )
              else
                const SizedBox(width: 12),
              Hero(
                tag: 'chatbot',
                child: Container(
                  decoration: BoxDecoration(
                    borderRadius: BorderRadius.circular(12),
                    color: Colors.white,
                    border: Border.all(
                      color: isDark
                          ? kAccent.withValues(alpha: 0.72)
                          : const Color(0xFFB5935A).withValues(alpha: 0.85),
                      width: 1.5,
                    ),
                    boxShadow: [
                      BoxShadow(
                        color: Colors.black.withValues(alpha: 0.18),
                        blurRadius: 8,
                        offset: const Offset(0, 2),
                      ),
                    ],
                  ),
                  height: 38,
                  width: 38,
                  padding: const EdgeInsets.all(4),
                  child: Image.asset(
                    'assets/images/ai.png',
                    fit: BoxFit.contain,
                  ),
                ),
              ),
            ],
          ),
          backgroundColor: Colors.transparent,
          foregroundColor: (isDark || _customChatbotBg.isNotEmpty)
              ? Colors.white
              : const Color(0xFF231A13),
          elevation: 0,
          scrolledUnderElevation: 0,
          flexibleSpace: ValueListenableBuilder<Map<String, String>>(
            valueListenable: AppState.instance.chatBackgrounds,
            builder: (_, _, _) {
              final hasWall = _customChatbotBg.isNotEmpty;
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
          title: GestureDetector(
            onTap: _showAurexInfoSheet,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(
                  'Aurex !',
                  style: GoogleFonts.moiraiOne(
                    fontSize: 25,
                    letterSpacing: 3.5,
                    fontWeight: FontWeight.w700,
                    color: (isDark || _customChatbotBg.isNotEmpty)
                        ? Colors.white
                        : const Color(0xFF231A13),
                    shadows: _customChatbotBg.isNotEmpty
                        ? const [
                            Shadow(color: Color(0xAA000000), blurRadius: 8),
                          ]
                        : null,
                  ),
                ),
                if (_botTyping)
                  const Padding(
                    padding: EdgeInsets.only(top: 1),
                    child: AppBarTypingText(
                      key: ValueKey('ai_typing'),
                      text: 'Thinking',
                    ),
                  ),
              ],
            ),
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
                if (value == 'wallpaper') {
                  showWallpaperPickerSheet(
                    context,
                    title: 'Aurex Wallpaper',
                    currentValue: AppState.instance
                        .getEffectiveChatBackground('__chatbot__'),
                    onSelected: (val) =>
                        AppState.instance.setChatBackground('__chatbot__', val),
                  );
                } else if (value == 'select') {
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
                  value: 'wallpaper',
                  child: Row(
                    children: [
                      Icon(
                        Icons.wallpaper_rounded,
                        size: 18,
                        color: c.textPrimary,
                      ),
                      const SizedBox(width: 10),
                      Text(
                        'Chat Wallpaper',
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
        body: ValueListenableBuilder<Map<String, String>>(
          valueListenable: AppState.instance.chatBackgrounds,
          builder: (_, _, _) => WallpaperBackground(
            value: _customChatbotBg,
            scrimOpacity: 0.42,
            child: ValueListenableBuilder<Map<String, dynamic>>(
              valueListenable: AppState.instance.allChats,
          builder: (_, _, _) {
            final messages = AppState.instance.getChatMessages(_chatId);

            final hasWall = _customChatbotBg.isNotEmpty;
            final accent = isDark ? kAccent : const Color(0xFFB5935A);
            final emptyTitleColor =
                (isDark || hasWall) ? Colors.white : c.textPrimary;
            final emptySubColor = (isDark || hasWall)
                ? Colors.white.withValues(alpha: 0.78)
                : c.textSecondary;

            return Container(
              decoration: hasWall
                  ? null
                  : BoxDecoration(
                      gradient: RadialGradient(
                        center: const Alignment(0, -0.35),
                        radius: 1.15,
                        colors: isDark
                            ? (c.isAmoled
                                ? const [Color(0xFF0A0F14), Color(0xFF000000)]
                                : const [Color(0xFF172D58), Color(0xFF070B16)])
                            : const [Color(0xFFFAF4E8), Color(0xFFE0CFB6)],
                      ),
                    ),
              child: Stack(
              children: [
                Column(
                  children: [
                    SizedBox(
                      height:
                          MediaQuery.paddingOf(context).top + kToolbarHeight + 8,
                    ),
                    Expanded(
                      child: messages.isEmpty
                          ? Center(
                              child: SingleChildScrollView(
                                padding: const EdgeInsets.fromLTRB(
                                  20,
                                  12,
                                  20,
                                  96,
                                ),
                                child: ConstrainedBox(
                                  constraints:
                                      const BoxConstraints(maxWidth: 420),
                                  child: Column(
                                    mainAxisSize: MainAxisSize.min,
                                    children: [
                                      Container(
                                        width: 74,
                                        height: 74,
                                        padding: const EdgeInsets.all(12),
                                        decoration: BoxDecoration(
                                          color: Colors.white,
                                          borderRadius:
                                              BorderRadius.circular(22),
                                          border: Border.all(
                                            color:
                                                accent.withValues(alpha: 0.7),
                                            width: 1.6,
                                          ),
                                          boxShadow: [
                                            BoxShadow(
                                              color: accent.withValues(
                                                alpha: isDark ? 0.24 : 0.22,
                                              ),
                                              blurRadius: 24,
                                              offset: const Offset(0, 8),
                                            ),
                                          ],
                                        ),
                                        child: Image.asset(
                                          'assets/images/ai.png',
                                          fit: BoxFit.contain,
                                        ),
                                      ),
                                      const SizedBox(height: 18),
                                      Text(
                                        'Ask Aurex anything',
                                        textAlign: TextAlign.center,
                                        style: GoogleFonts.josefinSans(
                                          fontSize: 22,
                                          fontWeight: FontWeight.w700,
                                          letterSpacing: 0.3,
                                          color: emptyTitleColor,
                                          shadows: hasWall
                                              ? const [
                                                  Shadow(
                                                    color: Color(0xAA000000),
                                                    blurRadius: 8,
                                                  ),
                                                ]
                                              : null,
                                        ),
                                      ),
                                      const SizedBox(height: 5),
                                      Text(
                                        'Thoughtful answers, drafts & image analysis',
                                        textAlign: TextAlign.center,
                                        style: GoogleFonts.spaceGrotesk(
                                          fontSize: 12.5,
                                          color: emptySubColor,
                                          shadows: hasWall
                                              ? const [
                                                  Shadow(
                                                    color: Color(0x99000000),
                                                    blurRadius: 6,
                                                  ),
                                                ]
                                              : null,
                                        ),
                                      ),
                                      const SizedBox(height: 24),
                                      GridView.count(
                                        crossAxisCount: 2,
                                        shrinkWrap: true,
                                        physics:
                                            const NeverScrollableScrollPhysics(),
                                        mainAxisSpacing: 10,
                                        crossAxisSpacing: 10,
                                        childAspectRatio: 1.85,
                                        children: [
                                          for (final item in const [
                                            (
                                              icon: Icons
                                                  .lightbulb_outline_rounded,
                                              title: 'Spark an idea',
                                              prompt: 'Explain something cool',
                                            ),
                                            (
                                              icon: Icons.edit_note_rounded,
                                              title: 'Draft a reply',
                                              prompt: 'Help me draft a message',
                                            ),
                                            (
                                              icon: Icons.bolt_rounded,
                                              title: 'Quick tips',
                                              prompt:
                                                  'Give me 3 productivity tips',
                                            ),
                                            (
                                              icon: Icons.auto_stories_outlined,
                                              title: 'Fun fact',
                                              prompt:
                                                  'Tell me a quick fun fact',
                                            ),
                                          ])
                                            Material(
                                              color: c.surface.withValues(
                                                alpha: hasWall ? 0.90 : 1.0,
                                              ),
                                              borderRadius:
                                                  BorderRadius.circular(16),
                                              clipBehavior: Clip.antiAlias,
                                              child: InkWell(
                                                onTap: () {
                                                  HapticFeedback
                                                      .selectionClick();
                                                  _sendQuickPrompt(item.prompt);
                                                },
                                                child: Container(
                                                  padding: const EdgeInsets
                                                      .symmetric(
                                                    horizontal: 12,
                                                    vertical: 10,
                                                  ),
                                                  decoration: BoxDecoration(
                                                    borderRadius:
                                                        BorderRadius.circular(
                                                      16,
                                                    ),
                                                    border: Border.all(
                                                      color: c.border,
                                                      width: 0.9,
                                                    ),
                                                  ),
                                                  child: Column(
                                                    crossAxisAlignment:
                                                        CrossAxisAlignment
                                                            .start,
                                                    mainAxisAlignment:
                                                        MainAxisAlignment
                                                            .spaceBetween,
                                                    children: [
                                                      Icon(
                                                        item.icon,
                                                        size: 18,
                                                        color: accent,
                                                      ),
                                                      Text(
                                                        item.title,
                                                        maxLines: 1,
                                                        overflow: TextOverflow
                                                            .ellipsis,
                                                        style: GoogleFonts
                                                            .josefinSans(
                                                          fontSize: 13.5,
                                                          fontWeight:
                                                              FontWeight.w600,
                                                          color: c.textPrimary,
                                                        ),
                                                      ),
                                                    ],
                                                  ),
                                                ),
                                              ),
                                            ),
                                        ],
                                      ),
                                    ],
                                  ),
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
            ),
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
