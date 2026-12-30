import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/link_preview_service.dart';
import 'package:aera/core/services/pinned_message_service.dart';
import 'package:aera/core/services/reaction_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/vanish_service.dart';
import 'package:aera/core/services/vault_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/widgets/cached_chat_image.dart';
import 'package:aera/widgets/chat/link_preview_card.dart';
import 'package:aera/widgets/chat/voice_note_bubble.dart';
import 'package:aera/widgets/local_image_preview.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:cached_network_image/cached_network_image.dart';
import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

class MessageBubble extends StatelessWidget {
  final Map<String, dynamic> message;
  final String currentUserName;
  final bool isGroup;
  final bool showSeenIndicator;
  final bool isSeen;
  final bool canDeleteForEveryone;
  final bool canDeleteForMe;
  final bool canSaveImage;
  final bool highlightAurexBubble;
  final VoidCallback onReply;
  final VoidCallback? onTapQuoted;
  final VoidCallback? onSelect;
  final bool selectionMode;
  final bool isSelected;
  final bool samePrevSender;
  final bool sameNextSender;
  final VoidCallback? onToggleSelect;
  final VoidCallback? onDeleteForEveryone;
  final VoidCallback? onDeleteForMe;
  final Future<void> Function(String imageUrl)? onSaveImage;

  const MessageBubble({
    super.key,
    required this.message,
    required this.currentUserName,
    required this.onReply,
    this.isGroup = false,
    this.showSeenIndicator = true,
    this.isSeen = false,
    this.canDeleteForEveryone = true,
    this.canDeleteForMe = true,
    this.canSaveImage = true,
    this.highlightAurexBubble = true,
    this.onTapQuoted,
    this.onSelect,
    this.selectionMode = false,
    this.isSelected = false,
    this.samePrevSender = false,
    this.sameNextSender = false,
    this.onToggleSelect,
    this.onDeleteForEveryone,
    this.onDeleteForMe,
    this.onSaveImage,
  });

  @override
  Widget build(BuildContext context) {
    final bool isSentByMe = message['user_sent'] == 'yes';
    final String type = message['type']?.toString() ?? 'message';
    final String chatId = message['chat_id']?.toString() ?? '';
    final String msgId = message['conversation_id']?.toString() ?? '';
    final String originalRawMsg = message['msg']?.toString() ?? '';

    Widget? buildReactionOverlay() {
      if (chatId.isEmpty || msgId.isEmpty || type == 'temp') return null;
      return ValueListenableBuilder<Map<String, Map<String, Map<String, String>>>>(
        valueListenable: ReactionService.instance.all,
        builder: (_, _, _) {
          final counts = ReactionService.instance.groupedCounts(
            chatId,
            msgId,
          );
          if (counts.isEmpty) return const SizedBox.shrink();
          final myEmail = AuthService.instance.currentEmail ?? '';
          final myEmoji = ReactionService.instance
                  .reactionsForMessage(chatId, msgId)[myEmail] ??
              '';
          return Wrap(
            spacing: 4,
            runSpacing: 4,
            children: counts.entries.map((e) {
              final active = e.key == myEmoji;
              return GestureDetector(
                onTap: () {
                  HapticFeedback.selectionClick();
                  ReactionService.instance.toggleReaction(
                    chatId: chatId,
                    msgId: msgId,
                    userEmail: myEmail,
                    emoji: e.key,
                  );
                },
                child: Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 6,
                    vertical: 1.5,
                  ),
                  decoration: BoxDecoration(
                    color: active
                        ? kPrimaryVariant
                        : const Color(0xFF141D32),
                    borderRadius: BorderRadius.circular(12),
                    border: Border.all(
                      color: active ? kAccent : kDivider,
                      width: 1,
                    ),
                    boxShadow: [
                      BoxShadow(
                        color: Colors.black.withValues(alpha: 0.28),
                        blurRadius: 4,
                        offset: const Offset(0, 1),
                      ),
                    ],
                  ),
                  child: Text(
                    e.value > 1 ? '${e.key} ${e.value}' : e.key,
                    style: GoogleFonts.exo2(
                      fontSize: 11,
                      color: Colors.white,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                ),
              );
            }).toList(),
          );
        },
      );
    }

    Widget wrapWithReactions(Widget bubble) {
      if (chatId.isEmpty || msgId.isEmpty || type == 'temp') return bubble;
      Offset? tapPos;
      return GestureDetector(
        onDoubleTapDown: (details) => tapPos = details.globalPosition,
        onDoubleTap: () {
          HapticFeedback.lightImpact();
          final box = context.findRenderObject() as RenderBox?;
          final fallback = box != null
              ? box.localToGlobal(box.size.center(Offset.zero))
              : Offset(MediaQuery.sizeOf(context).width / 2,
                  MediaQuery.sizeOf(context).height / 2);
          _showQuickReactionPicker(
            context,
            chatId,
            msgId,
            tapPos ?? fallback,
          );
        },
        child: bubble,
      );
    }

    final reactionOverlay = buildReactionOverlay();

    // Decrypt Vault Mode messages transparently if passphrase matches
    if (VaultService.isEncrypted(originalRawMsg)) {
      return ValueListenableBuilder<Map<String, String>>(
        valueListenable: VaultService.instance.chatKeys,
        builder: (_, _, _) {
          final decrypted =
              VaultService.instance.tryDecrypt(chatId, originalRawMsg);
          final displayText = decrypted ?? 'Encrypted message (set Vault key)';
          return wrapWithReactions(
            _buildBubbleFor(
              context,
              isSentByMe: isSentByMe,
              type: 'message',
              rawMsg: displayText,
              reactionOverlay: reactionOverlay,
              isVaultEncrypted: true,
              isVaultLocked: decrypted == null,
            ),
          );
        },
      );
    }

    final vanish = VanishService.tryUnwrap(originalRawMsg);

    if (vanish != null) {
      return wrapWithReactions(
        _buildBubbleFor(
          context,
          isSentByMe: isSentByMe,
          type: type,
          rawMsg: vanish.body,
          reactionOverlay: reactionOverlay,
          vanishPayload: vanish,
        ),
      );
    }

    return wrapWithReactions(
      _buildBubbleFor(
        context,
        isSentByMe: isSentByMe,
        type: type,
        rawMsg: originalRawMsg,
        reactionOverlay: reactionOverlay,
      ),
    );
  }

  void _showQuickReactionPicker(
    BuildContext context,
    String chatId,
    String msgId,
    Offset anchor,
  ) {
    final myEmail = AuthService.instance.currentEmail ?? '';
    final activeEmoji =
        ReactionService.instance.reactionsForMessage(chatId, msgId)[myEmail] ??
            '';
    final screen = MediaQuery.sizeOf(context);
    final c = AppThemeColors.of(context);
    const barWidth = 286.0;
    const barHeight = 52.0;

    final left = (anchor.dx - barWidth / 2)
        .clamp(12.0, (screen.width - barWidth - 12.0).clamp(12.0, double.infinity));
    final top = (anchor.dy - barHeight - 28.0)
        .clamp(MediaQuery.paddingOf(context).top + 56.0, screen.height - barHeight - 96.0);

    showGeneralDialog<void>(
      context: context,
      barrierDismissible: true,
      barrierLabel: 'Dismiss reactions',
      barrierColor: Colors.black.withValues(alpha: 0.16),
      transitionDuration: const Duration(milliseconds: 170),
      pageBuilder: (ctx, _, _) => Stack(
        children: [
          Positioned(
            left: left,
            top: top,
            width: barWidth,
            height: barHeight,
            child: Material(
              color: Colors.transparent,
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 10),
                decoration: BoxDecoration(
                  color: c.isDark
                      ? const Color(0xFF141D32)
                      : c.surface,
                  borderRadius: BorderRadius.circular(28),
                  border: Border.all(
                    color: c.isDark
                        ? Colors.white.withValues(alpha: 0.12)
                        : c.border,
                    width: 1,
                  ),
                  boxShadow: [
                    BoxShadow(
                      color: Colors.black.withValues(alpha: 0.34),
                      blurRadius: 18,
                      offset: const Offset(0, 6),
                    ),
                  ],
                ),
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                  children: ReactionService.quickEmojis.map((emoji) {
                    final isActive = emoji == activeEmoji;
                    return InkWell(
                      borderRadius: BorderRadius.circular(20),
                      onTap: () {
                        HapticFeedback.selectionClick();
                        ReactionService.instance.toggleReaction(
                          chatId: chatId,
                          msgId: msgId,
                          userEmail: myEmail,
                          emoji: emoji,
                        );
                        Navigator.pop(ctx);
                      },
                      child: AnimatedContainer(
                        duration: const Duration(milliseconds: 140),
                        width: 40,
                        height: 40,
                        alignment: Alignment.center,
                        decoration: BoxDecoration(
                          color: isActive
                              ? kPrimaryVariant.withValues(alpha: 0.45)
                              : Colors.transparent,
                          shape: BoxShape.circle,
                        ),
                        child: Text(
                          emoji,
                          style: TextStyle(fontSize: isActive ? 25 : 23),
                        ),
                      ),
                    );
                  }).toList(),
                ),
              ),
            ),
          ),
        ],
      ),
      transitionBuilder: (ctx, anim, _, child) {
        final curved = CurvedAnimation(parent: anim, curve: Curves.easeOutBack);
        return FadeTransition(
          opacity: anim,
          child: ScaleTransition(
            scale: Tween<double>(begin: 0.82, end: 1.0).animate(curved),
            alignment: Alignment(
              ((anchor.dx - left) / barWidth * 2 - 1).clamp(-1.0, 1.0),
              0.8,
            ),
            child: child,
          ),
        );
      },
    );
  }

  Widget _buildBubbleFor(
    BuildContext context, {
    required bool isSentByMe,
    required String type,
    required String rawMsg,
    Widget? reactionOverlay,
    bool isVaultEncrypted = false,
    bool isVaultLocked = false,
    VanishPayload? vanishPayload,
  }) {

    if (type == 'temp') {
      return _buildOptimisticBubble(context, rawMsg);
    }

    final parsedImage =
        type != 'reply'
            ? MessageParser.parseImageMessage(rawMsg, type: type)
            : null;
    final parsedReply =
        type == 'reply' ? MessageParser.parseReplyMessage(rawMsg) : null;

    final timeStr = MessageParser.formatTime(message['timestamp']);

    if (selectionMode) {
      final c = AppThemeColors.of(context);
      final accent = c.isDark ? kPendingBubbleColor : kPrimaryVariant;
      final hasId = message['conversation_id'] != null;

      return GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: hasId ? onToggleSelect : null,
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 160),
          color: isSelected
              ? accent.withValues(alpha: c.isDark ? 0.14 : 0.08)
              : Colors.transparent,
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.center,
            children: [
              Padding(
                padding: const EdgeInsets.only(left: 12, bottom: 10),
                child: Icon(
                  isSelected
                      ? Icons.check_circle_rounded
                      : Icons.radio_button_unchecked_rounded,
                  size: 20,
                  color: hasId
                      ? (isSelected ? accent : c.textSecondary)
                      : c.textSecondary.withValues(alpha: 0.35),
                ),
              ),
              Expanded(
                child: IgnorePointer(
                  child: _buildBubbleContainer(
                    context,
                    isSentByMe: isSentByMe,
                    parsedImage: parsedImage,
                    parsedReply: parsedReply,
                    rawMsg: rawMsg,
                    isVaultEncrypted: isVaultEncrypted,
                    isVaultLocked: isVaultLocked,
                    vanishPayload: vanishPayload,
                  ),
                ),
              ),
            ],
          ),
        ),
      );
    }

    return _TapRevealBubble(
      isSentByMe: isSentByMe,
      timeStr: timeStr,
      showSeen: showSeenIndicator,
      isSeen: isSeen,
      chatId: message['chat_id']?.toString() ?? '',
      msgId: message['conversation_id']?.toString() ?? '',
      reactionOverlay: reactionOverlay,
      onLongPressStart: (details) => _showContextMenu(
        context,
        details.globalPosition,
        isSentByMe: isSentByMe,
        parsedImage: parsedImage,
        parsedReply: parsedReply,
        rawMsg: rawMsg,
      ),
      child: _buildBubbleContainer(
        context,
        isSentByMe: isSentByMe,
        parsedImage: parsedImage,
        parsedReply: parsedReply,
        rawMsg: rawMsg,
        isVaultEncrypted: isVaultEncrypted,
        isVaultLocked: isVaultLocked,
        vanishPayload: vanishPayload,
      ),
    );
  }

  Widget _buildContextualReplyBubble(
    BuildContext context, {
    required bool isSentByMe,
    required ParsedReplyMessage parsedReply,
    required Color bubbleColor,
    required String seenDot,
  }) {
    final c = AppThemeColors.of(context);
    final kind = parsedReply.kind ?? '';
    final quotedImg = MessageParser.parseImageMessage(parsedReply.quotedBody);

    final IconData eyebrowIcon;
    final String eyebrowText;
    if (kind == 'note') {
      eyebrowIcon = Icons.sticky_note_2_outlined;
      eyebrowText = isSentByMe ? 'Replied to note' : '${parsedReply.senderName} · note';
    } else if (kind == 'story') {
      eyebrowIcon = Icons.amp_stories_outlined;
      eyebrowText = isSentByMe ? 'Replied to story' : '${parsedReply.senderName} · story';
    } else {
      eyebrowIcon = Icons.motion_photos_on_rounded;
      eyebrowText = isSentByMe ? 'Replied to Wisp' : '${parsedReply.senderName} · Wisp';
    }

    final align = isSentByMe ? CrossAxisAlignment.end : CrossAxisAlignment.start;
    final bodyTextColor = c.isAmoled ? kAmoledTextPrimary : Colors.black;
    final eyebrowColor = c.textSecondary.withValues(alpha: 0.85);

    Widget previewCard;
    if (kind == 'note') {
      previewCard = Container(
        constraints: const BoxConstraints(maxWidth: 220),
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
        decoration: BoxDecoration(
          color: c.isDark
              ? Colors.white.withValues(alpha: c.isAmoled ? 0.08 : 0.1)
              : const Color(0xFFFAF6F0),
          borderRadius: BorderRadius.circular(14),
          border: Border.all(
            color: c.isDark
                ? Colors.white.withValues(alpha: 0.12)
                : kLightBorder.withValues(alpha: 0.85),
            width: 0.8,
          ),
        ),
        child: Text(
          parsedReply.quotedBody,
          maxLines: 3,
          overflow: TextOverflow.ellipsis,
          style: GoogleFonts.josefinSans(
            fontSize: 13,
            fontStyle: FontStyle.italic,
            color: c.isDark ? Colors.white70 : const Color(0xFF4F3E31),
          ),
        ),
      );
    } else if (quotedImg != null) {
      // Portrait Story or Wisp thumbnail card
      previewCard = GestureDetector(
        onTap: () {
          HapticFeedback.selectionClick();
          showFullScreenImageDialog(context, quotedImg.imageUrl);
        },
        child: Stack(
          children: [
            ClipRRect(
              borderRadius: BorderRadius.circular(14),
              child: SizedBox(
                width: kind == 'story' ? 82 : 96,
                height: kind == 'story' ? 118 : 108,
                child: CachedChatImage(
                  imageUrl: quotedImg.imageUrl,
                  fit: BoxFit.cover,
                  memCacheWidth: 240,
                ),
              ),
            ),
            if (kind == 'wisp')
              Positioned(
                top: 6,
                left: 6,
                child: Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 6,
                    vertical: 2,
                  ),
                  decoration: BoxDecoration(
                    color: Colors.black.withValues(alpha: 0.56),
                    borderRadius: BorderRadius.circular(10),
                  ),
                  child: Text(
                    'Wisp',
                    style: GoogleFonts.exo2(
                      color: Colors.white,
                      fontSize: 9.5,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
              ),
          ],
        ),
      );
    } else {
      // Text story mini gradient card
      previewCard = Container(
        width: 96,
        height: 118,
        padding: const EdgeInsets.all(10),
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(14),
          gradient: LinearGradient(
            begin: Alignment.topLeft,
            end: Alignment.bottomRight,
            colors: c.isDark
                ? const [Color(0xFF1A3263), Color(0xFF0A0D1A)]
                : const [Color(0xFF8B725E), Color(0xFF4F3E31)],
          ),
        ),
        alignment: Alignment.center,
        child: Text(
          parsedReply.quotedBody,
          maxLines: 4,
          overflow: TextOverflow.ellipsis,
          textAlign: TextAlign.center,
          style: GoogleFonts.josefinSans(
            color: Colors.white,
            fontSize: 11.5,
            fontWeight: FontWeight.w600,
            height: 1.2,
          ),
        ),
      );
    }

    return Align(
      alignment: isSentByMe ? Alignment.centerRight : Alignment.centerLeft,
      child: Padding(
        padding: EdgeInsets.only(
          bottom: 10,
          right: isSentByMe ? 12 : 48,
          left: isSentByMe ? 48 : 12,
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: align,
          children: [
            Padding(
              padding: const EdgeInsets.only(bottom: 5, left: 4, right: 4),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(eyebrowIcon, size: 12, color: eyebrowColor),
                  const SizedBox(width: 4),
                  Text(
                    eyebrowText,
                    style: GoogleFonts.exo2(
                      fontSize: 11,
                      fontWeight: FontWeight.w500,
                      color: eyebrowColor,
                    ),
                  ),
                ],
              ),
            ),
            previewCard,
            const SizedBox(height: 5),
            Container(
              constraints: const BoxConstraints(maxWidth: 260),
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              decoration: BoxDecoration(
                color: bubbleColor,
                borderRadius: BorderRadius.only(
                  topLeft: const Radius.circular(16),
                  topRight: const Radius.circular(16),
                  bottomLeft: Radius.circular(isSentByMe ? 16 : 5),
                  bottomRight: Radius.circular(isSentByMe ? 5 : 16),
                ),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.end,
                mainAxisSize: MainAxisSize.min,
                children: [
                  _buildHighlightedText(
                    parsedReply.replyBody,
                    style: GoogleFonts.josefinSans(
                      color: bodyTextColor,
                      fontSize: 14,
                    ),
                  ),
                  if (seenDot.isNotEmpty) ...[
                    const SizedBox(height: 1),
                    _buildTimestampText(seenDot),
                  ],
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildOptimisticBubble(BuildContext context, String rawMsg) {
    final c = AppThemeColors.of(context);
    final localImagePath = message['local_image_path']?.toString();
    if (localImagePath != null && localImagePath.isNotEmpty) {
      final caption = message['caption']?.toString().trim() ?? '';
      return Padding(
        padding: const EdgeInsets.only(bottom: 10, right: 12, left: 100),
        child: Align(
          alignment: Alignment.topRight,
          child: Container(
            constraints: const BoxConstraints(maxWidth: 320),
            decoration: const BoxDecoration(
              color: kPendingBubbleColor,
              borderRadius: BorderRadius.only(
                bottomLeft: Radius.circular(15),
                bottomRight: Radius.circular(15),
                topLeft: Radius.circular(15),
              ),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: [
                Padding(
                  padding: const EdgeInsets.all(4),
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(12),
                    child: LocalImagePreview(
                      path: localImagePath,
                      fit: BoxFit.cover,
                      cacheWidth: 400,
                      errorBuilder: (_, _, _) => const SizedBox(
                        height: 120,
                        child: Center(child: Icon(Icons.broken_image)),
                      ),
                    ),
                  ),
                ),
                if (caption.isNotEmpty)
                  Padding(
                    padding: const EdgeInsets.fromLTRB(10, 4, 10, 2),
                    child: _buildHighlightedText(
                      caption,
                      style: GoogleFonts.josefinSans(
                    color: c.isAmoled ? kAmoledTextPrimary : Colors.black,
                  ),
                    ),
                  ),
                const Align(
                  alignment: Alignment.bottomRight,
                  child: Padding(
                    padding: EdgeInsets.only(left: 8, right: 8, bottom: 4, top: 2),
                    child: Icon(
                      Icons.schedule_rounded,
                      size: 13,
                      color: Colors.black54,
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      );
    }

    if (MessageParser.isReplyMessage(
      rawMsg,
      type: message['type']?.toString(),
    )) {
      final parsed = MessageParser.parseReplyMessage(rawMsg);
      return Align(
        alignment: Alignment.centerRight,
        child: Padding(
          padding: const EdgeInsets.only(bottom: 10, right: 12, left: 48),
          child: Container(
            constraints: const BoxConstraints(maxWidth: 275),
            decoration: const BoxDecoration(
              borderRadius: BorderRadius.only(
                bottomLeft: Radius.circular(15),
                topLeft: Radius.circular(15),
                bottomRight: Radius.circular(15),
                topRight: Radius.zero,
              ),
              color: kSentBubbleColor,
            ),
            padding: const EdgeInsets.all(5),
            child: IntrinsicWidth(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  _buildQuotedHeader(
                    sender: parsed.senderName == currentUserName.trim() ||
                            parsed.senderName.isEmpty
                        ? 'You'
                        : parsed.senderName,
                    quotedBody: parsed.quotedBody,
                    accentColor: kPendingBubbleColor,
                    context: context,
                  ),
                  Padding(
                    padding: const EdgeInsets.fromLTRB(6, 6, 6, 2),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      crossAxisAlignment: CrossAxisAlignment.end,
                      children: [
                        Flexible(
                          child: _buildHighlightedText(
                            parsed.replyBody,
                            style: GoogleFonts.josefinSans(
                              color: Colors.black,
                              fontSize: 14,
                            ),
                          ),
                        ),
                        const SizedBox(width: 6),
                        const Icon(
                          Icons.schedule_rounded,
                          size: 12,
                          color: Colors.black54,
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      );
    }

    return Padding(
      padding: const EdgeInsets.only(left: 12, right: 12, bottom: 10),
      child: Align(
        alignment: Alignment.topRight,
        child: Container(
          constraints: const BoxConstraints(maxWidth: 270),
          decoration: const BoxDecoration(
            borderRadius: BorderRadius.only(
              bottomLeft: Radius.circular(15),
              topLeft: Radius.circular(15),
              bottomRight: Radius.circular(15),
              topRight: Radius.zero,
            ),
            color: kPendingBubbleColor,
          ),
          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.end,
            children: [
              Flexible(
                child: _buildHighlightedText(
                  rawMsg,
                  style: GoogleFonts.josefinSans(
                    color: c.isAmoled ? kAmoledTextPrimary : Colors.black,
                  ),
                ),
              ),
              const SizedBox(width: 5),
              const Icon(
                Icons.schedule_rounded,
                size: 12,
                color: Colors.black54,
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildBubbleContainer(
    BuildContext context, {
    required bool isSentByMe,
    required ParsedImageMessage? parsedImage,
    required ParsedReplyMessage? parsedReply,
    required String rawMsg,
    bool isVaultEncrypted = false,
    bool isVaultLocked = false,
    VanishPayload? vanishPayload,
  }) {
    final seenDot =
        isSentByMe && showSeenIndicator ? (isSeen ? '◯' : '⬤') : '';

    final String senderId = message['sender_id']?.toString() ?? '';
    final String senderName = message['sender_name']?.toString() ?? '';
    final bool isAurexAi = highlightAurexBubble &&
        !isSentByMe &&
        senderId != 'chatbot' &&
        (senderId == 'Aurex AI' ||
            senderName == 'Aurex AI' ||
            rawMsg.startsWith('Aurex AI\n'));

    final c = AppThemeColors.of(context);
    final bubbleColor = isSentByMe
        ? c.sentBubble
        : (isAurexAi ? c.aurexBubble : c.receivedBubble);

    final bool showGroupSender =
        !isSentByMe && (isGroup || isAurexAi) && !samePrevSender;
    final String senderPic = isAurexAi
        ? AppConstants.aiAvatarUrl
        : (message['sender_prof_pic']?.toString() ??
            AppConstants.defaultAvatarUrl);
    final String headerName = isAurexAi ? 'Aurex AI' : senderName;
    final String displayMsg =
        isAurexAi ? rawMsg.replaceFirst(RegExp(r'^Aurex AI\s+'), '') : rawMsg;

    final parsedVoice = parsedReply == null && parsedImage == null
        ? MessageParser.parseVoiceMessage(
            rawMsg,
            type: message['type']?.toString(),
          )
        : null;
    if (parsedVoice != null) {
      return Align(
        alignment: isSentByMe ? Alignment.centerRight : Alignment.centerLeft,
        child: Padding(
          padding: EdgeInsets.only(
            bottom: sameNextSender ? 3 : 10,
            right: isSentByMe ? 12 : 48,
            left: isSentByMe ? 48 : 12,
          ),
          child: Container(
            padding: const EdgeInsets.fromLTRB(10, 9, 12, 8),
            decoration: BoxDecoration(
              color: bubbleColor,
              borderRadius: BorderRadius.only(
                topLeft: Radius.circular(
                  !isSentByMe && samePrevSender ? 6 : 16,
                ),
                topRight: Radius.circular(
                  isSentByMe && samePrevSender ? 6 : 16,
                ),
                bottomLeft: Radius.circular(
                  !isSentByMe ? (sameNextSender ? 6 : 4) : 16,
                ),
                bottomRight: Radius.circular(
                  isSentByMe ? (sameNextSender ? 6 : 4) : 16,
                ),
              ),
              border: c.isDark
                  ? Border.all(
                      color: Colors.white.withValues(alpha: c.isAmoled ? 0.08 : 0.06),
                      width: 0.7,
                    )
                  : Border.all(color: c.border.withValues(alpha: 0.6), width: 0.7),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: [
                if (showGroupSender) ...[
                  Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      UserAvatar(imageUrl: senderPic, size: 18),
                      const SizedBox(width: 6),
                      Text(
                        headerName.isNotEmpty ? headerName : 'Member',
                        style: GoogleFonts.exo2(
                          fontSize: 11.5,
                          fontWeight: FontWeight.w600,
                          color: c.isDark ? kAccent : kPrimaryVariant,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 6),
                ],
                VoiceNoteBubble(
                  voice: parsedVoice,
                  isSentByMe: isSentByMe,
                  seenDot: seenDot,
                ),
              ],
            ),
          ),
        ),
      );
    }

    if (parsedReply != null) {
      if (parsedReply.kind == 'note' ||
          parsedReply.kind == 'story' ||
          parsedReply.kind == 'wisp') {
        return _buildContextualReplyBubble(
          context,
          isSentByMe: isSentByMe,
          parsedReply: parsedReply,
          bubbleColor: bubbleColor,
          seenDot: seenDot,
        );
      }

      final quotedSender =
          parsedReply.senderName == currentUserName.trim()
              ? 'You'
              : parsedReply.senderName;

      return Align(
        alignment: isSentByMe ? Alignment.centerRight : Alignment.centerLeft,
        child: Padding(
          padding: EdgeInsets.only(
            bottom: 10,
            right: isSentByMe ? 12 : 48,
            left: isSentByMe ? 48 : 12,
          ),
          child: Container(
            constraints: const BoxConstraints(maxWidth: 275),
            decoration: BoxDecoration(
              borderRadius: isSentByMe
                  ? const BorderRadius.only(
                      bottomLeft: Radius.circular(15),
                      topLeft: Radius.circular(15),
                      bottomRight: Radius.circular(15),
                      topRight: Radius.zero,
                    )
                  : const BorderRadius.only(
                      bottomLeft: Radius.circular(15),
                      bottomRight: Radius.circular(15),
                      topRight: Radius.circular(15),
                      topLeft: Radius.zero,
                    ),
              color: bubbleColor,
            ),
            padding: const EdgeInsets.all(5),
            child: IntrinsicWidth(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  if (showGroupSender)
                    Padding(
                      padding: const EdgeInsets.only(left: 2),
                      child: _buildGroupSenderHeader(
                        senderPic,
                        headerName,
                        isAmoled: c.isAmoled,
                      ),
                    ),
                  GestureDetector(
                    onTap: onTapQuoted,
                    child: _buildQuotedHeader(
                      sender: quotedSender,
                      quotedBody: parsedReply.quotedBody,
                      accentColor: isSentByMe ? kAccent : kPrimaryVariant,
                      context: context,
                    ),
                  ),
                  Padding(
                    padding: const EdgeInsets.fromLTRB(6, 6, 6, 2),
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(maxHeight: 150),
                      child: SingleChildScrollView(
                        child: _buildHighlightedText(
                          parsedReply.replyBody,
                          style: GoogleFonts.josefinSans(
                            color: c.isAmoled
                                ? kAmoledTextPrimary
                                : Colors.black,
                            fontSize: 14,
                          ),
                        ),
                      ),
                    ),
                  ),
                  if (LinkPreviewService.extractFirstUrl(
                        parsedReply.replyBody,
                      ) !=
                      null)
                    LinkPreviewCard(
                      url: LinkPreviewService.extractFirstUrl(
                        parsedReply.replyBody,
                      )!,
                    ),
                  if (seenDot.isNotEmpty)
                    Align(
                      alignment: Alignment.topRight,
                      child: Padding(
                        padding: const EdgeInsets.only(
                          left: 6,
                          right: 6,
                          top: 1,
                        ),
                        child: _buildTimestampText(seenDot),
                      ),
                    ),
                ],
              ),
            ),
          ),
        ),
      );
    }

    if (parsedImage != null) {
      return Padding(
        padding: EdgeInsets.only(
          bottom: 10,
          right: isSentByMe ? 12 : 100,
          left: isSentByMe ? 100 : 12,
        ),
        child: Align(
          alignment: isSentByMe ? Alignment.centerRight : Alignment.centerLeft,
          child: Container(
            constraints: const BoxConstraints(maxWidth: 320),
            decoration: BoxDecoration(
              color: bubbleColor,
              borderRadius: isSentByMe
                  ? const BorderRadius.only(
                      bottomLeft: Radius.circular(15),
                      bottomRight: Radius.circular(15),
                      topLeft: Radius.circular(15),
                    )
                  : const BorderRadius.only(
                      bottomLeft: Radius.circular(15),
                      bottomRight: Radius.circular(15),
                      topRight: Radius.circular(15),
                    ),
            ),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
              if (showGroupSender)
                Padding(
                  padding: const EdgeInsets.fromLTRB(8, 4, 8, 0),
                  child: _buildGroupSenderHeader(
                    senderPic,
                    headerName,
                    isAmoled: c.isAmoled,
                  ),
                ),
              Padding(
                padding: const EdgeInsets.all(4),
                child: GestureDetector(
                  onTap: () {
                    HapticFeedback.selectionClick();
                    showFullScreenImageDialog(context, parsedImage.imageUrl);
                  },
                  child: Stack(
                    children: [
                      ClipRRect(
                        borderRadius: BorderRadius.circular(12),
                        child: RepaintBoundary(
                          child: CachedChatImage(
                            filterQuality: FilterQuality.high,
                            imageUrl: parsedImage.imageUrl,
                            fit: BoxFit.cover,
                            memCacheWidth: 400,
                            placeholder: (_, _) => const SizedBox(
                              height: 120,
                              child: Center(
                                child: SizedBox(
                                  height: 20,
                                  width: 20,
                                  child: CircularProgressIndicator(
                                    strokeWidth: 2,
                                    color: Colors.black,
                                  ),
                                ),
                              ),
                            ),
                            errorWidget: (_, _, _) =>
                                const Icon(Icons.broken_image),
                          ),
                        ),
                      ),
                      if (parsedImage.isSavedWisp)
                        Positioned(
                          top: 8,
                          left: 8,
                          child: Container(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 8,
                              vertical: 4,
                            ),
                            decoration: BoxDecoration(
                              color: Colors.black.withValues(alpha: 0.56),
                              borderRadius: BorderRadius.circular(14),
                              border: Border.all(
                                color: Colors.white.withValues(alpha: 0.16),
                                width: 0.7,
                              ),
                            ),
                            child: Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                const Icon(
                                  Icons.bookmark_rounded,
                                  size: 12,
                                  color: Colors.white,
                                ),
                                const SizedBox(width: 4),
                                Text(
                                  'Saved Wisp',
                                  style: GoogleFonts.exo2(
                                    color: Colors.white,
                                    fontSize: 10.5,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ),
                    ],
                  ),
                ),
              ),
              if (parsedImage.caption.isNotEmpty &&
                  !parsedImage.caption.contains('https'))
                Padding(
                  padding: const EdgeInsets.fromLTRB(10, 4, 10, 4),
                  child: _buildHighlightedText(
                    parsedImage.caption,
                    style: GoogleFonts.josefinSans(
                    color: c.isAmoled ? kAmoledTextPrimary : Colors.black,
                  ),
                  ),
                ),
              if (seenDot.isNotEmpty)
                Align(
                  alignment: Alignment.bottomRight,
                  child: Padding(
                    padding: const EdgeInsets.only(
                      left: 8,
                      right: 8,
                      bottom: 4,
                    ),
                    child: _buildTimestampText(seenDot),
                  ),
                ),
            ],
          ),
        ),
        ),
      );
    }

    // Standard text message
    final double bottomGap = sameNextSender ? 3 : 10;
    final BorderRadius bubbleRadius = isSentByMe
        ? BorderRadius.only(
            topLeft: const Radius.circular(15),
            bottomLeft: const Radius.circular(15),
            topRight: samePrevSender
                ? const Radius.circular(5)
                : Radius.zero,
            bottomRight: sameNextSender
                ? const Radius.circular(5)
                : const Radius.circular(15),
          )
        : BorderRadius.only(
            topRight: const Radius.circular(15),
            bottomRight: const Radius.circular(15),
            topLeft: samePrevSender
                ? const Radius.circular(5)
                : Radius.zero,
            bottomLeft: sameNextSender
                ? const Radius.circular(5)
                : const Radius.circular(15),
          );

    return Padding(
      padding: EdgeInsets.only(left: 12, right: 12, bottom: bottomGap),
      child: Align(
        alignment: isSentByMe ? Alignment.topRight : Alignment.topLeft,
        child: Container(
          constraints: const BoxConstraints(maxWidth: 270),
          decoration: BoxDecoration(
            borderRadius: bubbleRadius,
            color: bubbleColor,
          ),
          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
          child: Column(
            crossAxisAlignment:
                isSentByMe ? CrossAxisAlignment.end : CrossAxisAlignment.start,
            children: [
              if (showGroupSender)
                _buildGroupSenderHeader(
                  senderPic,
                  headerName,
                  isAmoled: c.isAmoled,
                ),
              if (isVaultEncrypted)
                Row(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.center,
                  children: [
                    Icon(
                      isVaultLocked
                          ? Icons.lock_rounded
                          : Icons.shield_outlined,
                      size: 13,
                      color: c.isAmoled
                          ? kAmoledTextSecondary
                          : Colors.black.withValues(alpha: 0.52),
                    ),
                    const SizedBox(width: 5),
                    Flexible(
                      child: _buildHighlightedText(
                        displayMsg,
                        style: GoogleFonts.josefinSans(
                          color: c.isAmoled
                              ? (isVaultLocked
                                  ? kAmoledTextSecondary
                                  : kAmoledTextPrimary)
                              : (isVaultLocked
                                  ? Colors.black.withValues(alpha: 0.65)
                                  : Colors.black),
                          fontStyle: isVaultLocked
                              ? FontStyle.italic
                              : FontStyle.normal,
                        ),
                      ),
                    ),
                  ],
                )
              else
                _buildHighlightedText(
                  displayMsg,
                  style: GoogleFonts.josefinSans(
                    color: c.isAmoled ? kAmoledTextPrimary : Colors.black,
                  ),
                ),
              if (vanishPayload != null)
                Padding(
                  padding: const EdgeInsets.only(top: 5, bottom: 2),
                  child: _VanishProgressBar(
                    key: ValueKey('vanish_${vanishPayload.expiresAtMs}'),
                    payload: vanishPayload,
                  ),
                ),
              if (LinkPreviewService.extractFirstUrl(displayMsg) != null)
                LinkPreviewCard(
                  url: LinkPreviewService.extractFirstUrl(displayMsg)!,
                ),
              if (seenDot.isNotEmpty) ...[
                const SizedBox(height: 1),
                _buildTimestampText(seenDot),
              ],
            ],
          ),
        ),
      ),
    );
  }

  Color _senderAccentColor(String senderName, {bool isAmoled = false}) {
    if (isAmoled) {
      if (senderName == 'Aurex AI') return kAccentVariant;
      const darkPalette = [
        Color(0xFF78D7FF),
        Color(0xFFC4A1FF),
        Color(0xFFFF98A8),
        Color(0xFF6FE3B0),
        Color(0xFFFFC178),
        Color(0xFF9FB4FF),
      ];
      var hash = 0;
      for (final code in senderName.codeUnits) {
        hash = (hash * 31 + code) & 0x7fffffff;
      }
      return darkPalette[hash % darkPalette.length];
    }
    if (senderName == 'Aurex AI') return const Color(0xFF14356E);
    const palette = [
      Color(0xFF102A5C),
      Color(0xFF531D5E),
      Color(0xFF6B1D2F),
      Color(0xFF154734),
      Color(0xFF4F2B13),
      Color(0xFF252D70),
    ];
    var hash = 0;
    for (final code in senderName.codeUnits) {
      hash = (hash * 31 + code) & 0x7fffffff;
    }
    return palette[hash % palette.length];
  }

  Widget _buildGroupSenderHeader(
    String senderPic,
    String senderName, {
    bool isAmoled = false,
  }) {
    final accent = _senderAccentColor(senderName, isAmoled: isAmoled);
    return Container(
      padding: const EdgeInsets.fromLTRB(1.5, 2, 7, 2),
      decoration: BoxDecoration(
        color: isAmoled
            ? Colors.white.withValues(alpha: 0.08)
            : Colors.black.withValues(alpha: 0.075),
        borderRadius: BorderRadius.circular(10),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          ClipRRect(
            borderRadius: BorderRadius.circular(8),
            child: CachedNetworkImage(
              imageUrl: senderPic,
              height: 18,
              width: 18,
              fit: BoxFit.cover,
              color:
                  (isAmoled && senderName == 'Aurex AI') ? Colors.white : null,
              errorWidget: (_, _, _) => const Icon(Icons.person, size: 14),
            ),
          ),
          const SizedBox(width: 6),
          Flexible(
            child: Text(
              senderName,
              overflow: TextOverflow.ellipsis,
              style: GoogleFonts.exo2(
                fontSize: 11.5,
                fontWeight: FontWeight.w700,
                letterSpacing: 0.2,
                color: accent,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildQuotedHeader({
    required String sender,
    required String quotedBody,
    required Color accentColor,
    required BuildContext? context,
  }) {
    final isAmoled = context != null && AppThemeColors.of(context).isAmoled;
    final quotedImg = MessageParser.parseImageMessage(quotedBody);
    final tintBg = isAmoled
        ? Colors.white.withValues(alpha: 0.07)
        : Colors.black.withValues(alpha: 0.08);
    final barColor = isAmoled
        ? Colors.white.withValues(alpha: 0.42)
        : Colors.black.withValues(alpha: 0.35);
    final senderColor = isAmoled
        ? kAmoledTextPrimary
        : Colors.black.withValues(alpha: 0.8);
    final bodyColor = isAmoled
        ? kAmoledTextSecondary
        : Colors.black.withValues(alpha: 0.68);

    return ClipRRect(
      borderRadius: BorderRadius.circular(10),
      child: Container(
        width: double.infinity,
        decoration: BoxDecoration(
          color: tintBg,
          border: Border(left: BorderSide(color: barColor, width: 3)),
        ),
        padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 7),
        child: quotedImg != null
            ? Row(
                children: [
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Text(
                          sender,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: GoogleFonts.exo2(
                            fontSize: 11.5,
                            color: senderColor,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                        const SizedBox(height: 2),
                        Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Icon(
                              Icons.photo_outlined,
                              size: 13,
                              color: bodyColor,
                            ),
                            const SizedBox(width: 4),
                            Text(
                              'Photo',
                              style: GoogleFonts.josefinSans(
                                fontSize: 12.5,
                                color: bodyColor,
                              ),
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(width: 8),
                  GestureDetector(
                    onTap: context == null
                        ? null
                        : () {
                            HapticFeedback.selectionClick();
                            showFullScreenImageDialog(
                              context,
                              quotedImg.imageUrl,
                            );
                          },
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(7),
                      child: CachedChatImage(
                        imageUrl: quotedImg.imageUrl,
                        width: 40,
                        height: 40,
                        fit: BoxFit.cover,
                      ),
                    ),
                  ),
                ],
              )
            : Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: [
                  Text(
                    sender,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: GoogleFonts.exo2(
                      fontSize: 11.5,
                      color: senderColor,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                  const SizedBox(height: 2),
                  _buildHighlightedText(
                    quotedBody,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: GoogleFonts.josefinSans(
                      fontSize: 12.5,
                      color: bodyColor,
                      height: 1.25,
                    ),
                  ),
                ],
              ),
      ),
    );
  }

  static final RegExp _tokenHighlightRegex = RegExp(
    '(@aurex\\b|${LinkPreviewService.urlRegex.pattern})',
    caseSensitive: false,
  );

  Widget _buildHighlightedText(
    String text, {
    required TextStyle style,
    int? maxLines,
    TextOverflow? overflow,
  }) {
    final matches = _tokenHighlightRegex.allMatches(text).toList();
    if (matches.isEmpty) {
      return Text(
        text,
        style: style,
        maxLines: maxLines,
        overflow: overflow,
      );
    }

    final onDarkBubble = (style.color?.computeLuminance() ?? 0.0) > 0.5;
    final tokenFg = onDarkBubble ? kAccentVariant : const Color(0xFF0E2A5C);
    final mentionBg = onDarkBubble
        ? kAccent.withValues(alpha: 0.18)
        : const Color(0xFF0E2A5C).withValues(alpha: 0.12);

    final spans = <InlineSpan>[];
    var lastEnd = 0;
    for (final m in matches) {
      if (m.start > lastEnd) {
        spans.add(TextSpan(text: text.substring(lastEnd, m.start)));
      }
      final token = text.substring(m.start, m.end);
      final isUrl = token.toLowerCase().startsWith('http://') ||
          token.toLowerCase().startsWith('https://');
      if (isUrl) {
        var cleanUrl = token;
        var trailing = '';
        while (cleanUrl.endsWith('.') ||
            cleanUrl.endsWith(',') ||
            cleanUrl.endsWith(')') ||
            cleanUrl.endsWith('!') ||
            cleanUrl.endsWith('?')) {
          trailing = cleanUrl[cleanUrl.length - 1] + trailing;
          cleanUrl = cleanUrl.substring(0, cleanUrl.length - 1);
        }
        spans.add(
          TextSpan(
            text: cleanUrl,
            style: style.copyWith(
              color: tokenFg,
              decoration: TextDecoration.underline,
              decorationColor: tokenFg,
              fontWeight: FontWeight.w600,
            ),
            recognizer: maxLines != null
                ? null
                : (TapGestureRecognizer()
                  ..onTap = () {
                    HapticFeedback.selectionClick();
                    LinkPreviewService.instance.openUrl(cleanUrl);
                  }),
          ),
        );
        if (trailing.isNotEmpty) {
          spans.add(TextSpan(text: trailing));
        }
      } else if (maxLines != null) {
        spans.add(
          TextSpan(
            text: token,
            style: style.copyWith(
              color: tokenFg,
              fontWeight: FontWeight.w700,
            ),
          ),
        );
      } else {
        final baseSize = style.fontSize ?? 14.0;
        spans.add(
          WidgetSpan(
            alignment: PlaceholderAlignment.middle,
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 0.5),
              decoration: BoxDecoration(
                color: mentionBg,
                borderRadius: BorderRadius.circular(7),
              ),
              child: Text(
                token,
                style: style.copyWith(
                  fontSize: (baseSize - 1.5).clamp(10.0, baseSize),
                  color: tokenFg,
                  fontWeight: FontWeight.w700,
                ),
              ),
            ),
          ),
        );
      }
      lastEnd = m.end;
    }
    if (lastEnd < text.length) {
      spans.add(TextSpan(text: text.substring(lastEnd)));
    }

    return Text.rich(
      TextSpan(style: style, children: spans),
      maxLines: maxLines,
      overflow: overflow,
    );
  }

  Widget _buildTimestampText(String text) {
    return Text(
      text,
      overflow: TextOverflow.ellipsis,
      style: GoogleFonts.spaceGrotesk(
        fontSize: 10,
        color: Colors.white,
        fontWeight: FontWeight.w400,
        shadows: const [
          Shadow(offset: Offset(2, 2), blurRadius: 4, color: Colors.black),
        ],
      ),
    );
  }

  void _showContextMenu(
    BuildContext context,
    Offset globalPosition, {
    required bool isSentByMe,
    required ParsedImageMessage? parsedImage,
    required ParsedReplyMessage? parsedReply,
    required String rawMsg,
  }) {
    HapticFeedback.mediumImpact();
    final dateStr = MessageParser.formatDate(message['timestamp']);
    final timeStr = MessageParser.formatTime(message['timestamp']);
    final timestampLabel = [
      if (dateStr.isNotEmpty) dateStr,
      if (timeStr.isNotEmpty) timeStr,
    ].join(' • ');

    final parsedVoice = MessageParser.parseVoiceMessage(
      rawMsg,
      type: message['type']?.toString(),
    );
    final textToCopy = parsedVoice != null
        ? 'Voice note (${MessageParser.formatDuration(parsedVoice.durationSeconds)})'
        : (parsedImage != null
            ? parsedImage.caption
            : (parsedReply?.replyBody ?? rawMsg));

    final screenSize = MediaQuery.of(context).size;
    const double menuWidth = 216;
    final double left = isSentByMe
        ? (screenSize.width - menuWidth - 16).clamp(16.0, screenSize.width)
        : globalPosition.dx.clamp(16.0, screenSize.width - menuWidth - 16);
    final double top =
        globalPosition.dy.clamp(90.0, screenSize.height - 290.0);

    final hasDeleteActions = (canDeleteForMe && onDeleteForMe != null) ||
        (isSentByMe && canDeleteForEveryone && onDeleteForEveryone != null);

    final c = AppThemeColors.of(context);
    showGeneralDialog<String>(
      context: context,
      barrierDismissible: true,
      barrierLabel: 'Message actions',
      barrierColor: Colors.black45,
      transitionDuration: const Duration(milliseconds: 150),
      pageBuilder: (dialogContext, _, _) {
        return Stack(
          children: [
            Positioned(
              left: left,
              top: top,
              width: menuWidth,
              child: Material(
                color: Colors.transparent,
                child: Container(
                  decoration: BoxDecoration(
                    color: c.surface,
                    borderRadius: BorderRadius.circular(18),
                    border: Border.all(color: c.border, width: 1),
                    boxShadow: const [
                      BoxShadow(
                        color: Colors.black45,
                        blurRadius: 18,
                        offset: Offset(0, 8),
                      ),
                    ],
                  ),
                  padding: const EdgeInsets.symmetric(vertical: 6),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      if (timestampLabel.isNotEmpty) ...[
                        Padding(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 14,
                            vertical: 7,
                          ),
                          child: Row(
                            children: [
                              Icon(
                                Icons.schedule_rounded,
                                size: 13,
                                color: c.textSecondary,
                              ),
                              const SizedBox(width: 7),
                              Text(
                                timestampLabel,
                                style: GoogleFonts.spaceGrotesk(
                                  fontSize: 11,
                                  color: c.textSecondary,
                                  fontWeight: FontWeight.w500,
                                ),
                              ),
                            ],
                          ),
                        ),
                        Divider(
                          height: 1,
                          thickness: 0.8,
                          color: c.divider,
                        ),
                      ],
                      _MenuActionTile(
                        icon: Icons.reply_rounded,
                        iconColor:
                            c.isDark ? kPendingBubbleColor : kPrimaryVariant,
                        label: 'Reply',
                        onTap: () => Navigator.pop(dialogContext, 'reply'),
                      ),
                      if (textToCopy.trim().isNotEmpty)
                        _MenuActionTile(
                          icon: Icons.content_copy_rounded,
                          iconColor: c.textPrimary,
                          label: parsedImage != null
                              ? 'Copy Caption'
                              : 'Copy Text',
                          onTap: () => Navigator.pop(dialogContext, 'copy'),
                        ),
                      if (parsedImage != null &&
                          canSaveImage &&
                          onSaveImage != null)
                        _MenuActionTile(
                          icon: Icons.download_rounded,
                          iconColor: c.textPrimary,
                          label: 'Save Image',
                          onTap: () => Navigator.pop(dialogContext, 'save_img'),
                        ),
                      if (message['conversation_id'] != null &&
                          (message['chat_id']?.toString() ?? '').isNotEmpty) ...[
                        () {
                          final cid = message['chat_id'].toString();
                          final mid = message['conversation_id'].toString();
                          final isPinned = PinnedMessageService.instance
                                  .forChat(cid)?['msg_id']
                                  ?.toString() ==
                              mid;
                          return _MenuActionTile(
                            icon: isPinned
                                ? Icons.push_pin_rounded
                                : Icons.push_pin_outlined,
                            iconColor: c.textPrimary,
                            label: isPinned ? 'Unpin' : 'Pin',
                            onTap: () => Navigator.pop(
                              dialogContext,
                              isPinned ? 'unpin' : 'pin',
                            ),
                          );
                        }(),
                      ],
                      if (onSelect != null &&
                          message['conversation_id'] != null)
                        _MenuActionTile(
                          icon: Icons.checklist_rounded,
                          iconColor: c.textPrimary,
                          label: 'Select',
                          onTap: () => Navigator.pop(dialogContext, 'select'),
                        ),
                      if (isGroup)
                        _MenuActionTile(
                          icon: Icons.info_outline_rounded,
                          iconColor: c.textPrimary,
                          label: 'Info',
                          onTap: () => Navigator.pop(dialogContext, 'info'),
                        ),
                      if (hasDeleteActions)
                        Padding(
                          padding: const EdgeInsets.symmetric(vertical: 2),
                          child: Divider(
                            height: 1,
                            thickness: 0.8,
                            color: c.divider,
                          ),
                        ),
                      if (canDeleteForMe && onDeleteForMe != null)
                        _MenuActionTile(
                          icon: Icons.visibility_off_outlined,
                          iconColor: c.textSecondary,
                          label: 'Delete for me',
                          textColor: c.textSecondary,
                          onTap: () =>
                              Navigator.pop(dialogContext, 'delete_for_me'),
                        ),
                      if (isSentByMe &&
                          canDeleteForEveryone &&
                          onDeleteForEveryone != null)
                        _MenuActionTile(
                          icon: Icons.delete_outline_rounded,
                          iconColor: const Color(0xFFD96B6B),
                          label: 'Delete for everyone',
                          textColor: const Color(0xFFD96B6B),
                          onTap: () => Navigator.pop(dialogContext, 'delete'),
                        ),
                    ],
                  ),
                ),
              ),
            ),
          ],
        );
      },
      transitionBuilder: (_, animation, _, child) {
        final curved = CurvedAnimation(
          parent: animation,
          curve: Curves.easeOutCubic,
        );
        return FadeTransition(
          opacity: animation,
          child: ScaleTransition(
            scale: Tween<double>(begin: 0.94, end: 1.0).animate(curved),
            alignment:
                isSentByMe ? Alignment.centerRight : Alignment.centerLeft,
            child: child,
          ),
        );
      },
    ).then((value) async {
      if (value == 'delete') {
        onDeleteForEveryone?.call();
      } else if (value == 'delete_for_me') {
        onDeleteForMe?.call();
      } else if (value == 'reply') {
        onReply();
      } else if (value == 'select') {
        onSelect?.call();
      } else if (value == 'pin') {
        final cid = message['chat_id']?.toString() ?? '';
        final mid = message['conversation_id']?.toString() ?? '';
        final sender = message['user_sent'] == 'yes'
            ? 'You'
            : (message['sender_name']?.toString() ?? 'User');
        final raw = message['msg']?.toString() ?? '';
        final preview = raw.trim().startsWith('enc:v1:')
            ? 'Encrypted message'
            : raw.trim().startsWith('{"_v":1,')
                ? 'Disappearing message'
                : MessageParser.extractDisplayPreview(
                    raw,
                    type: message['type']?.toString(),
                  );
        PinnedMessageService.instance.pinMessage(
          chatId: cid,
          msgId: mid,
          preview: preview,
          senderName: sender,
          pinnedBy: AuthService.instance.currentEmail ?? '',
        );
      } else if (value == 'unpin') {
        final cid = message['chat_id']?.toString() ?? '';
        PinnedMessageService.instance.unpinMessage(cid);
      } else if (value == 'copy') {
        await Clipboard.setData(ClipboardData(text: textToCopy));
        if (context.mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(
              content: Text('Copied to clipboard'),
              duration: Duration(seconds: 1),
            ),
          );
        }
      } else if (value == 'info' && context.mounted) {
        _showMessageInfoDialog(context);
      } else if (value == 'save_img' && parsedImage != null) {
        await onSaveImage?.call(parsedImage.imageUrl);
        if (context.mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(
              content: Text('Image saved to gallery'),
              duration: Duration(seconds: 1),
            ),
          );
        }
      }
    });
  }

  void _showMessageInfoDialog(BuildContext context) {
    final seenMap = MessageParser.decodeSeenMap(message['msg_seen']);
    final myEmail = AuthService.instance.currentEmail;
    final senderId = message['sender_id']?.toString();

    final targetIds = seenMap.keys
        .where((id) => id != senderId && id != myEmail)
        .toList();

    final timeStr = MessageParser.formatTime(message['timestamp']);
    final dateStr = MessageParser.formatDate(message['timestamp']);

    showDialog<void>(
      context: context,
      builder: (ctx) => Dialog(
        backgroundColor: kSurface,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(20),
          side: const BorderSide(color: kInputBorder),
        ),
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: FutureBuilder<List<Map<String, dynamic>>>(
            future: chatApi.getUsersByIds(targetIds),
            builder: (_, snapshot) {
              final users = snapshot.data ?? [];
              final userById = {
                for (final u in users) u['user_id']?.toString() ?? '': u,
              };

              final seenUsers = <String>[];
              final pendingUsers = <String>[];
              for (final id in targetIds) {
                if (seenMap[id] == true) {
                  seenUsers.add(id);
                } else {
                  pendingUsers.add(id);
                }
              }

              return ConstrainedBox(
                constraints: const BoxConstraints(maxHeight: 420),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        const Icon(
                          Icons.info_outline_rounded,
                          color: kTextPrimary,
                          size: 20,
                        ),
                        const SizedBox(width: 8),
                        Text(
                          'Message Info',
                          style: GoogleFonts.josefinSans(
                            fontSize: 17,
                            fontWeight: FontWeight.w600,
                            color: kTextPrimary,
                          ),
                        ),
                        const Spacer(),
                        if (timeStr.isNotEmpty)
                          Text(
                            '$dateStr • $timeStr',
                            style: GoogleFonts.spaceGrotesk(
                              fontSize: 11,
                              color: kTextSecondary,
                            ),
                          ),
                      ],
                    ),
                    const SizedBox(height: 10),
                    const Divider(height: 1, color: kDivider),
                    const SizedBox(height: 10),
                    if (snapshot.connectionState == ConnectionState.waiting)
                      const Padding(
                        padding: EdgeInsets.symmetric(vertical: 24),
                        child: Center(
                          child: CircularProgressIndicator(strokeWidth: 2),
                        ),
                      )
                    else if (targetIds.isEmpty)
                      Padding(
                        padding: const EdgeInsets.symmetric(vertical: 16),
                        child: Text(
                          'No other members in this message.',
                          style: GoogleFonts.josefinSans(color: kTextSecondary),
                        ),
                      )
                    else
                      Flexible(
                        child: SingleChildScrollView(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              _buildSeenSectionHeader(
                                'Seen by (${seenUsers.length})',
                                Icons.done_all_rounded,
                                kAccent,
                              ),
                              if (seenUsers.isEmpty)
                                Padding(
                                  padding: const EdgeInsets.only(
                                    left: 4,
                                    bottom: 10,
                                  ),
                                  child: Text(
                                    'No one yet',
                                    style: GoogleFonts.josefinSans(
                                      fontSize: 13,
                                      color: kTextSecondary,
                                    ),
                                  ),
                                )
                              else
                                ...seenUsers.map(
                                  (id) => _buildSeenUserRow(id, userById[id]),
                                ),
                              const SizedBox(height: 8),
                              _buildSeenSectionHeader(
                                'Delivered (${pendingUsers.length})',
                                Icons.done_rounded,
                                kTextSecondary,
                              ),
                              if (pendingUsers.isEmpty)
                                Padding(
                                  padding: const EdgeInsets.only(left: 4),
                                  child: Text(
                                    'Everyone has seen this message',
                                    style: GoogleFonts.josefinSans(
                                      fontSize: 13,
                                      color: kTextSecondary,
                                    ),
                                  ),
                                )
                              else
                                ...pendingUsers.map(
                                  (id) => _buildSeenUserRow(id, userById[id]),
                                ),
                            ],
                          ),
                        ),
                      ),
                    const SizedBox(height: 8),
                    Align(
                      alignment: Alignment.centerRight,
                      child: TextButton(
                        onPressed: () => Navigator.pop(ctx),
                        child: Text(
                          'Close',
                          style: GoogleFonts.josefinSans(color: kAccent),
                        ),
                      ),
                    ),
                  ],
                ),
              );
            },
          ),
        ),
      ),
    );
  }

  Widget _buildSeenSectionHeader(String title, IconData icon, Color color) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 6),
      child: Row(
        children: [
          Icon(icon, size: 15, color: color),
          const SizedBox(width: 6),
          Text(
            title,
            style: GoogleFonts.spaceGrotesk(
              fontSize: 12,
              fontWeight: FontWeight.w600,
              color: color,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildSeenUserRow(String id, Map<String, dynamic>? user) {
    final name = user?['name']?.toString() ?? id;
    final pic =
        user?['profile_pic']?.toString() ?? AppConstants.defaultAvatarUrl;
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        children: [
          UserAvatar(imageUrl: pic, size: 32, borderRadius: 10),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  name,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.josefinSans(
                    fontSize: 14,
                    fontWeight: FontWeight.w500,
                    color: kTextPrimary,
                  ),
                ),
                Text(
                  id,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 11,
                    color: kTextSecondary,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _MenuActionTile extends StatelessWidget {
  final IconData icon;
  final Color iconColor;
  final String label;
  final Color? textColor;
  final VoidCallback onTap;

  const _MenuActionTile({
    required this.icon,
    required this.iconColor,
    required this.label,
    required this.onTap,
    this.textColor,
  });

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return InkWell(
      onTap: () {
        HapticFeedback.selectionClick();
        onTap();
      },
      borderRadius: BorderRadius.circular(10),
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 9),
        child: Row(
          children: [
            Container(
              padding: const EdgeInsets.all(6),
              decoration: BoxDecoration(
                color: c.inputBg,
                borderRadius: BorderRadius.circular(8),
              ),
              child: Icon(icon, size: 17, color: iconColor),
            ),
            const SizedBox(width: 11),
            Expanded(
              child: Text(
                label,
                style: GoogleFonts.josefinSans(
                  fontSize: 14,
                  fontWeight: FontWeight.w500,
                  color: textColor ?? c.textPrimary,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _VanishProgressBar extends StatelessWidget {
  final VanishPayload payload;

  const _VanishProgressBar({super.key, required this.payload});

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final accent = c.isDark ? kAccent : kLightAppBar;
    final nowMs = DateTime.now().millisecondsSinceEpoch;
    final totalMs = (payload.ttlSeconds * 1000).clamp(1000, 86400 * 1000);
    final remainingMs = (payload.expiresAtMs - nowMs).clamp(0, totalMs);
    final startFrac = (remainingMs / totalMs).clamp(0.0, 1.0);

    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Icon(
          Icons.timer_outlined,
          size: 11,
          color: c.isAmoled
              ? kAmoledTextSecondary
              : Colors.black.withValues(alpha: 0.50),
        ),
        const SizedBox(width: 5),
        SizedBox(
          width: 72,
          child: TweenAnimationBuilder<double>(
            tween: Tween<double>(begin: startFrac, end: 0.0),
            duration: Duration(milliseconds: remainingMs),
            builder: (_, value, _) => ClipRRect(
              borderRadius: BorderRadius.circular(4),
              child: SizedBox(
                height: 3,
                child: LayoutBuilder(
                  builder: (_, box) => Stack(
                    children: [
                      Container(color: accent.withValues(alpha: 0.16)),
                      Container(
                        width: (box.maxWidth * value).clamp(0.0, box.maxWidth),
                        decoration: BoxDecoration(
                          borderRadius: BorderRadius.circular(4),
                          gradient: LinearGradient(
                            colors: [
                              accent.withValues(alpha: 0.65),
                              accent,
                            ],
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ),
      ],
    );
  }
}

class _TapRevealBubble extends StatefulWidget {
  final bool isSentByMe;
  final String timeStr;
  final bool showSeen;
  final bool isSeen;
  final String chatId;
  final String msgId;
  final Widget? reactionOverlay;
  final GestureLongPressStartCallback? onLongPressStart;
  final Widget child;

  const _TapRevealBubble({
    required this.isSentByMe,
    required this.timeStr,
    required this.showSeen,
    required this.isSeen,
    required this.child,
    this.chatId = '',
    this.msgId = '',
    this.reactionOverlay,
    this.onLongPressStart,
  });

  @override
  State<_TapRevealBubble> createState() => _TapRevealBubbleState();
}

class _TapRevealBubbleState extends State<_TapRevealBubble> {
  bool _showTime = false;

  void _toggleTime() {
    if (widget.timeStr.isEmpty) return;
    HapticFeedback.selectionClick();
    setState(() => _showTime = !_showTime);
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final statusSuffix = widget.isSentByMe && widget.showSeen
        ? (widget.isSeen ? ' • Seen' : ' • Sent')
        : '';

    final Widget bubbleContent = GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTap: _toggleTime,
      onLongPressStart: widget.onLongPressStart,
      child: widget.child,
    );

    if (widget.reactionOverlay == null ||
        widget.chatId.isEmpty ||
        widget.msgId.isEmpty) {
      return Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          bubbleContent,
          AnimatedSize(
            duration: const Duration(milliseconds: 200),
            curve: Curves.easeOutCubic,
            alignment: widget.isSentByMe
                ? Alignment.centerRight
                : Alignment.centerLeft,
            child: (_showTime && widget.timeStr.isNotEmpty)
                ? AnimatedOpacity(
                    duration: const Duration(milliseconds: 180),
                    opacity: _showTime ? 1.0 : 0.0,
                    child: Padding(
                      padding: EdgeInsets.only(
                        left: widget.isSentByMe ? 48 : 16,
                        right: widget.isSentByMe ? 16 : 48,
                        bottom: 8,
                      ),
                      child: Align(
                        alignment: widget.isSentByMe
                            ? Alignment.centerRight
                            : Alignment.centerLeft,
                        child: Text(
                          '${widget.timeStr}$statusSuffix',
                          style: GoogleFonts.spaceGrotesk(
                            fontSize: 10.5,
                            fontWeight: FontWeight.w500,
                            color: c.textSecondary,
                          ),
                        ),
                      ),
                    ),
                  )
                : const SizedBox.shrink(),
          ),
        ],
      );
    }

    return ValueListenableBuilder<Map<String, Map<String, Map<String, String>>>>(
      valueListenable: ReactionService.instance.all,
      builder: (_, _, _) {
        final hasReactions = ReactionService.instance
            .groupedCounts(widget.chatId, widget.msgId)
            .isNotEmpty;

        return Padding(
          padding: EdgeInsets.only(bottom: hasReactions && !_showTime ? 10 : 0),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              hasReactions
                  ? Stack(
                      clipBehavior: Clip.none,
                      children: [
                        bubbleContent,
                        Positioned(
                          bottom: -4,
                          left: widget.isSentByMe ? null : 16,
                          right: widget.isSentByMe ? 16 : null,
                          child: widget.reactionOverlay!,
                        ),
                      ],
                    )
                  : bubbleContent,
              AnimatedSize(
                duration: const Duration(milliseconds: 200),
                curve: Curves.easeOutCubic,
                alignment: widget.isSentByMe
                    ? Alignment.centerRight
                    : Alignment.centerLeft,
                child: (_showTime && widget.timeStr.isNotEmpty)
                    ? AnimatedOpacity(
                        duration: const Duration(milliseconds: 180),
                        opacity: _showTime ? 1.0 : 0.0,
                        child: Padding(
                          padding: EdgeInsets.only(
                            left: widget.isSentByMe ? 48 : 16,
                            right: widget.isSentByMe ? 16 : 48,
                            top: hasReactions ? 8 : 0,
                            bottom: 8,
                          ),
                          child: Align(
                            alignment: widget.isSentByMe
                                ? Alignment.centerRight
                                : Alignment.centerLeft,
                            child: Text(
                              '${widget.timeStr}$statusSuffix',
                              style: GoogleFonts.spaceGrotesk(
                                fontSize: 10.5,
                                fontWeight: FontWeight.w500,
                                color: c.textSecondary,
                              ),
                            ),
                          ),
                        ),
                      )
                    : const SizedBox.shrink(),
              ),
            ],
          ),
        );
      },
    );
  }
}
