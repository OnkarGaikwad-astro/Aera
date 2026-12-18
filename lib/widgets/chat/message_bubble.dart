import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:cached_network_image/cached_network_image.dart';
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
  final VoidCallback onReply;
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
    this.onDeleteForEveryone,
    this.onDeleteForMe,
    this.onSaveImage,
  });

  @override
  Widget build(BuildContext context) {
    final bool isSentByMe = message['user_sent'] == 'yes';
    final String type = message['type']?.toString() ?? 'message';
    final String rawMsg = message['msg']?.toString() ?? '';

    if (type == 'temp') {
      return _buildOptimisticBubble(rawMsg);
    }

    final parsedImage =
        type != 'reply' ? MessageParser.parseImageMessage(rawMsg) : null;
    final parsedReply =
        type == 'reply' ? MessageParser.parseReplyMessage(rawMsg) : null;

    return GestureDetector(
      onTap: parsedImage != null
          ? () {
              HapticFeedback.selectionClick();
              showFullScreenImageDialog(context, parsedImage.imageUrl);
            }
          : null,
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
      ),
    );
  }

  Widget _buildOptimisticBubble(String rawMsg) {
    if (rawMsg.contains('rpy')) {
      final parsed = MessageParser.parseReplyMessage(rawMsg);
      return Align(
        alignment: Alignment.centerRight,
        child: Padding(
          padding: const EdgeInsets.only(bottom: 10, right: 12, left: 48),
          child: Container(
            constraints: const BoxConstraints(maxWidth: 275),
            decoration: const BoxDecoration(
              borderRadius: BorderRadius.only(
                bottomLeft: Radius.circular(16),
                topLeft: Radius.circular(16),
                bottomRight: Radius.circular(16),
                topRight: Radius.circular(4),
              ),
              color: kSentBubbleColor,
            ),
            padding: const EdgeInsets.all(6),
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
                    context: null,
                  ),
                  Padding(
                    padding: const EdgeInsets.fromLTRB(6, 6, 6, 2),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      crossAxisAlignment: CrossAxisAlignment.end,
                      children: [
                        Flexible(
                          child: Text(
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
                child: Text(
                  rawMsg,
                  style: GoogleFonts.josefinSans(color: Colors.black),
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
  }) {
    final timeStr = MessageParser.formatTime(message['timestamp']);
    final seenSuffix = isSentByMe && showSeenIndicator
        ? (isSeen ? '  ◯' : '  ⬤')
        : '';

    final bubbleColor = isSentByMe ? kSentBubbleColor : kReceivedBubbleColor;

    // Group received messages show sender avatar + name header
    final bool showGroupSender = isGroup && !isSentByMe;
    final String senderPic =
        message['sender_prof_pic']?.toString() ?? AppConstants.defaultAvatarUrl;
    final String senderName = message['sender_name']?.toString() ?? '';

    if (parsedReply != null) {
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
                      bottomLeft: Radius.circular(16),
                      topLeft: Radius.circular(16),
                      bottomRight: Radius.circular(16),
                      topRight: Radius.circular(4),
                    )
                  : const BorderRadius.only(
                      bottomLeft: Radius.circular(16),
                      bottomRight: Radius.circular(16),
                      topRight: Radius.circular(16),
                      topLeft: Radius.circular(4),
                    ),
              color: bubbleColor,
            ),
            padding: const EdgeInsets.all(6),
            child: IntrinsicWidth(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  if (showGroupSender) _buildGroupSenderHeader(senderPic, senderName),
                  _buildQuotedHeader(
                    sender: quotedSender,
                    quotedBody: parsedReply.quotedBody,
                    accentColor: isSentByMe ? kAccent : kPrimaryVariant,
                    context: context,
                  ),
                  Padding(
                    padding: const EdgeInsets.fromLTRB(6, 6, 6, 2),
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(maxHeight: 150),
                      child: SingleChildScrollView(
                        child: Text(
                          parsedReply.replyBody,
                          style: GoogleFonts.josefinSans(
                            color: Colors.black,
                            fontSize: 14,
                          ),
                        ),
                      ),
                    ),
                  ),
                  if (timeStr.isNotEmpty)
                    Align(
                      alignment:
                          isSentByMe ? Alignment.topRight : Alignment.topLeft,
                      child: Padding(
                        padding: const EdgeInsets.only(
                          left: 6,
                          right: 6,
                          top: 2,
                        ),
                        child: _buildTimestampText('$timeStr$seenSuffix'),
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
        child: Container(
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
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              if (showGroupSender) _buildGroupSenderHeader(senderPic, senderName),
              Padding(
                padding: const EdgeInsets.all(4),
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(12),
                  child: RepaintBoundary(
                    child: CachedNetworkImage(
                      filterQuality: FilterQuality.high,
                      imageUrl: parsedImage.imageUrl,
                      fit: BoxFit.cover,
                      memCacheWidth: 400,
                      fadeInDuration: Duration.zero,
                      fadeOutDuration: Duration.zero,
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
                      errorWidget: (_, _, _) => const Icon(Icons.broken_image),
                    ),
                  ),
                ),
              ),
              if (parsedImage.caption.isNotEmpty &&
                  !parsedImage.caption.contains('https'))
                Padding(
                  padding: const EdgeInsets.only(left: 6, top: 2, right: 4),
                  child: Text(
                    parsedImage.caption,
                    style: GoogleFonts.josefinSans(color: Colors.black),
                  ),
                ),
              if (timeStr.isNotEmpty)
                Align(
                  alignment:
                      isSentByMe ? Alignment.bottomRight : Alignment.bottomLeft,
                  child: Padding(
                    padding: const EdgeInsets.only(
                      left: 8,
                      right: 8,
                      bottom: 4,
                    ),
                    child: _buildTimestampText('$timeStr$seenSuffix'),
                  ),
                ),
            ],
          ),
        ),
      );
    }

    // Standard text message
    return Padding(
      padding: const EdgeInsets.only(left: 12, right: 12, bottom: 10),
      child: Align(
        alignment: isSentByMe ? Alignment.topRight : Alignment.topLeft,
        child: Container(
          constraints: const BoxConstraints(maxWidth: 270),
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
                    topLeft: Radius.zero,
                    bottomRight: Radius.circular(15),
                    topRight: Radius.circular(15),
                  ),
            color: bubbleColor,
          ),
          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
          child: Column(
            crossAxisAlignment:
                isSentByMe ? CrossAxisAlignment.end : CrossAxisAlignment.start,
            children: [
              if (showGroupSender) _buildGroupSenderHeader(senderPic, senderName),
              Text(
                rawMsg,
                style: GoogleFonts.josefinSans(color: Colors.black),
              ),
              if (timeStr.isNotEmpty) ...[
                const SizedBox(height: 2),
                _buildTimestampText('$timeStr$seenSuffix'),
              ],
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildGroupSenderHeader(String senderPic, String senderName) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 3),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          ClipRRect(
            borderRadius: BorderRadius.circular(10),
            child: CachedNetworkImage(
              imageUrl: senderPic,
              height: 18,
              width: 18,
              fit: BoxFit.cover,
              errorWidget: (_, _, _) => const Icon(Icons.person, size: 14),
            ),
          ),
          const SizedBox(width: 6),
          Flexible(
            child: Text(
              senderName,
              overflow: TextOverflow.ellipsis,
              style: GoogleFonts.exo2(
                fontSize: 12,
                fontWeight: FontWeight.w600,
                color: Colors.black87,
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
    final quotedImg = MessageParser.parseImageMessage(quotedBody);
    final c = context != null ? AppThemeColors.of(context) : null;
    final bgColor = c == null
        ? kSurface.withValues(alpha: 0.9)
        : (c.isDark
            ? kSurface.withValues(alpha: 0.85)
            : Colors.white.withValues(alpha: 0.88));
    final bodyColor = c == null
        ? kTextPrimary.withValues(alpha: 0.92)
        : c.textPrimary.withValues(alpha: 0.92);
    final resolvedAccent =
        c == null ? accentColor : (c.isDark ? kPendingBubbleColor : kPrimaryVariant);

    return ClipRRect(
      borderRadius: BorderRadius.circular(11),
      child: Container(
        width: double.infinity,
        decoration: BoxDecoration(
          color: bgColor,
          border: Border(left: BorderSide(color: resolvedAccent, width: 3.5)),
        ),
        constraints: const BoxConstraints(maxHeight: 96),
        padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 7),
        child: SingleChildScrollView(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(Icons.reply_rounded, size: 12, color: resolvedAccent),
                  const SizedBox(width: 4),
                  Flexible(
                    child: Text(
                      sender,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.exo2(
                        fontSize: 12,
                        color: resolvedAccent,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 3),
              if (quotedImg != null && context != null)
                GestureDetector(
                  onTap: () {
                    HapticFeedback.selectionClick();
                    showFullScreenImageDialog(context, quotedImg.imageUrl);
                  },
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(8),
                    child: CachedNetworkImage(
                      imageUrl: quotedImg.imageUrl,
                      height: 54,
                      fit: BoxFit.cover,
                    ),
                  ),
                )
              else
                Text(
                  quotedBody,
                  maxLines: 3,
                  overflow: TextOverflow.ellipsis,
                  style: GoogleFonts.josefinSans(
                    fontSize: 12.5,
                    color: bodyColor,
                  ),
                ),
            ],
          ),
        ),
      ),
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

    final textToCopy = parsedImage != null
        ? parsedImage.caption
        : (parsedReply?.replyBody ?? rawMsg);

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
