import 'dart:async';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/sound_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/widgets/chat/chat_input_bar.dart';
import 'package:aera/widgets/chat/message_bubble.dart';
import 'package:aera/widgets/chat/typing_indicator.dart';
import 'package:aera/widgets/message_tile.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

class ChatbotPage extends StatefulWidget {
  const ChatbotPage({super.key});

  @override
  State<ChatbotPage> createState() => _ChatbotPageState();
}

class _ChatbotPageState extends State<ChatbotPage> with WidgetsBindingObserver {
  final TextEditingController _msgController = TextEditingController();
  late final String _myEmail;
  late final String _myName;
  late final String _chatId;

  RealtimeChannel? _messageChannel;
  Timer? _autoSyncTimer;

  bool _botTyping = false;
  int? _replyIndex;
  String _draftText = '';

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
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
      if (mapped['sender_id'] != _myEmail && mounted) {
        setState(() => _botTyping = false);
      }
    } else if (payload.eventType == PostgresChangeEvent.update) {
      AppState.instance.updateMessage(_chatId, mapped);
    }
  }

  Future<void> _syncNewMessages() async {
    final lastTs = AppState.instance.getLastTimestamp(_chatId);
    await chatApi.syncNewMessages(_chatId, afterTimestamp: lastTs);
  }

  Future<void> _handleSend() async {
    final text = _msgController.text.trim();
    if (text.isEmpty) return;

    final replyIdx = _replyIndex;
    final currentMessages = AppState.instance.getChatMessages(_chatId);

    _msgController.clear();
    setState(() {
      _draftText = '';
      _replyIndex = null;
      _botTyping = true;
    });

    HapticFeedback.heavyImpact();
    SoundService.instance.playSendPop();

    if (replyIdx != null && replyIdx < currentMessages.length) {
      final target = currentMessages[replyIdx];
      final senderName = (target['sender_name']?.toString() ?? '').isNotEmpty
          ? target['sender_name'].toString()
          : (target['sender_id']?.toString() ?? 'User');
      final original = MessageParser.extractDisplayPreview(
        target['msg']?.toString() ?? '',
      );
      final encoded = MessageParser.encodeReplyMessage(
        senderName: senderName,
        originalMsg: target['msg']?.toString() ?? '',
        replyText: text,
      );
      await SyncQueueService.instance.enqueueChatbotMessage(
        chatId: _chatId,
        senderEmail: _myEmail,
        senderName: _myName,
        msg: encoded,
        type: 'reply',
        aiPrompt:
            '{ $original } in the curly bracket all text is from another person and i was replying it so based on that text answer me following question dont give other information$text',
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

  Future<void> _clearChat() async {
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: kSurface,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(18),
          side: const BorderSide(color: kInputBorder),
        ),
        title: Text(
          'Clear Chat',
          style: GoogleFonts.josefinSans(
            fontWeight: FontWeight.w600,
            color: kTextPrimary,
          ),
        ),
        content: Text(
          'Clear all messages with Aurex AI?',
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
    _msgController.dispose();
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
              Navigator.pop(context);
            },
            icon: const Icon(Icons.arrow_back_ios_new_rounded),
          ),
          leadingWidth: 30,
          backgroundColor: isDark ? kSentMessage : kTextHint,
          title: Row(
            children: [
              Hero(
                tag: 'chatbot',
                child: Container(
                  decoration: BoxDecoration(
                    borderRadius: BorderRadius.circular(10),
                    color: Colors.white,
                  ),
                  height: 40,
                  width: 40,
                  padding: const EdgeInsets.all(2),
                  child: Image.asset('assets/images/ai.png', fit: BoxFit.cover),
                ),
              ),
              const SizedBox(width: 16),
              Text(
                'Aurex !',
                style: GoogleFonts.moiraiOne(
                  fontSize: 25,
                  letterSpacing: 5,
                  fontWeight: FontWeight.w900,
                  color: isDark
                      ? const Color.fromARGB(210, 226, 255, 252)
                      : Colors.black,
                ),
              ),
            ],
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
                if (value == 'clear') {
                  await _clearChat();
                }
              },
              itemBuilder: (_) => [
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
                              showSeenIndicator: false,
                              canDeleteForMe: false,
                              canSaveImage: false,
                              onReply: () =>
                                  setState(() => _replyIndex = realIndex),
                              onDeleteForEveryone: () =>
                                  _deleteMessage(msg['conversation_id']),
                            ),
                          );
                        },
                      ),
                    ),
                    TypingIndicator(isTyping: _botTyping),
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
                    hintText: 'Type a cosmic question . . .',
                    showMediaAndMention: false,
                    onChanged: (val) => setState(() => _draftText = val),
                    onSend: _handleSend,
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
