import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/widgets/cached_chat_image.dart';
import 'package:aera/widgets/local_image_preview.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:image_picker/image_picker.dart';
import 'package:lottie/lottie.dart';

class ChatComposeOverlay extends StatelessWidget {
  final List<XFile> selectedImages;
  final bool isUploadingImage;
  final Map<String, dynamic>? replyingToMessage;
  final String currentUserName;
  final String draftText;
  final bool isDark;
  final VoidCallback? onClearImage;
  final ValueChanged<int>? onRemoveImageAt;
  final VoidCallback? onAddMoreImages;
  final VoidCallback onCancelReply;

  const ChatComposeOverlay({
    super.key,
    required this.currentUserName,
    required this.draftText,
    required this.isDark,
    required this.onCancelReply,
    this.selectedImages = const [],
    this.isUploadingImage = false,
    this.replyingToMessage,
    this.onClearImage,
    this.onRemoveImageAt,
    this.onAddMoreImages,
  });

  @override
  Widget build(BuildContext context) {
    final hasOverlay = selectedImages.isNotEmpty ||
        replyingToMessage != null ||
        draftText.trim().isNotEmpty;

    return AnimatedSwitcher(
      duration: const Duration(milliseconds: 180),
      switchInCurve: Curves.easeOutCubic,
      switchOutCurve: Curves.easeInCubic,
      transitionBuilder: (child, anim) => FadeTransition(
        opacity: anim,
        child: SlideTransition(
          position: Tween<Offset>(
            begin: const Offset(0, 0.08),
            end: Offset.zero,
          ).animate(anim),
          child: child,
        ),
      ),
      child: hasOverlay
          ? Column(
              key: ValueKey(
                'overlay_${selectedImages.length}_${replyingToMessage?['conversation_id']}_${draftText.isNotEmpty}',
              ),
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                if (selectedImages.isNotEmpty)
                  _buildSelectedImagePreview(context),
                if (replyingToMessage != null) _buildReplyPreview(context),
                if (replyingToMessage == null && draftText.trim().isNotEmpty)
                  _buildDraftBubble(),
              ],
            )
          : const SizedBox.shrink(key: ValueKey('overlay_empty')),
    );
  }

  Widget _buildSelectedImagePreview(BuildContext context) {
    final c = AppThemeColors.of(context);
    final accent = c.isDark ? kPendingBubbleColor : kPrimaryVariant;

    return Padding(
      padding: const EdgeInsets.fromLTRB(12, 0, 12, 8),
      child: Container(
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(16),
          color: c.surface,
          border: Border.all(color: c.border, width: 1.1),
          boxShadow: [
            BoxShadow(
              color: Colors.black.withValues(alpha: c.isDark ? 0.28 : 0.08),
              blurRadius: 12,
              offset: const Offset(0, 4),
            ),
          ],
        ),
        padding: const EdgeInsets.fromLTRB(10, 8, 10, 10),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Icon(Icons.photo_library_outlined, size: 15, color: accent),
                const SizedBox(width: 6),
                Text(
                  '${selectedImages.length} photo${selectedImages.length == 1 ? '' : 's'} selected',
                  style: GoogleFonts.josefinSans(
                    fontSize: 12.5,
                    fontWeight: FontWeight.w600,
                    color: c.textPrimary,
                  ),
                ),
                const Spacer(),
                if (onClearImage != null)
                  GestureDetector(
                    onTap: onClearImage,
                    child: Text(
                      'Clear',
                      style: GoogleFonts.josefinSans(
                        fontSize: 12,
                        fontWeight: FontWeight.w500,
                        color: const Color(0xFFD96B6B),
                      ),
                    ),
                  ),
              ],
            ),
            const SizedBox(height: 8),
            SizedBox(
              height: 76,
              child: ListView.separated(
                scrollDirection: Axis.horizontal,
                itemCount:
                    selectedImages.length + (onAddMoreImages != null ? 1 : 0),
                separatorBuilder: (_, _) => const SizedBox(width: 8),
                itemBuilder: (_, index) {
                  if (index == selectedImages.length) {
                    return GestureDetector(
                      onTap: onAddMoreImages,
                      child: Container(
                        width: 72,
                        height: 76,
                        decoration: BoxDecoration(
                          color: c.inputBg,
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(color: c.border),
                        ),
                        child: Column(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            Icon(
                              Icons.add_photo_alternate_outlined,
                              size: 22,
                              color: accent,
                            ),
                            const SizedBox(height: 3),
                            Text(
                              'Add',
                              style: GoogleFonts.josefinSans(
                                fontSize: 11,
                                color: c.textSecondary,
                                fontWeight: FontWeight.w500,
                              ),
                            ),
                          ],
                        ),
                      ),
                    );
                  }

                  return Stack(
                    children: [
                      ClipRRect(
                        borderRadius: BorderRadius.circular(12),
                        child: LocalImagePreview(
                          path: selectedImages[index].path,
                          width: 76,
                          height: 76,
                          fit: BoxFit.cover,
                        ),
                      ),
                      if (isUploadingImage)
                        Positioned.fill(
                          child: ClipRRect(
                            borderRadius: BorderRadius.circular(12),
                            child: ColoredBox(
                              color: Colors.black38,
                              child: Lottie.asset(
                                'assets/lotties/Loading_Animation_blue.json',
                              ),
                            ),
                          ),
                        ),
                      Positioned(
                        right: 4,
                        top: 4,
                        child: GestureDetector(
                          onTap: () => onRemoveImageAt != null
                              ? onRemoveImageAt!(index)
                              : onClearImage?.call(),
                          child: Container(
                            padding: const EdgeInsets.all(3),
                            decoration: const BoxDecoration(
                              color: Colors.black54,
                              shape: BoxShape.circle,
                            ),
                            child: const Icon(
                              Icons.close_rounded,
                              color: Colors.white,
                              size: 13,
                            ),
                          ),
                        ),
                      ),
                    ],
                  );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildDraftBubble() {
    return Padding(
      padding: const EdgeInsets.only(left: 12, right: 12, bottom: 8),
      child: Align(
        alignment: Alignment.topRight,
        child: Container(
          constraints: const BoxConstraints(maxWidth: 270, maxHeight: 160),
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
          child: SingleChildScrollView(
            physics: const BouncingScrollPhysics(),
            child: Text(
              draftText,
              style: GoogleFonts.josefinSans(color: Colors.black),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildReplyPreview(BuildContext context) {
    final c = AppThemeColors.of(context);
    final accent = c.isDark ? kPendingBubbleColor : kPrimaryVariant;
    final msg = replyingToMessage!;
    final rawMsg = msg['msg']?.toString() ?? '';
    final isReplyType = msg['type']?.toString() == 'reply';
    final senderName = msg['sender_name']?.toString().trim() ?? '';
    final displaySender =
        (senderName.isNotEmpty && senderName == currentUserName.trim())
            ? 'You'
            : (senderName.isNotEmpty ? senderName : 'User');

    final quotedPreview = isReplyType
        ? MessageParser.parseReplyMessage(rawMsg).replyBody
        : rawMsg.replaceFirst(RegExp(r'^Aurex AI\s+'), '');
    final parsedImage = MessageParser.parseImageMessage(
      quotedPreview,
      type: msg['type']?.toString(),
    );

    return Align(
      alignment: Alignment.centerRight,
      child: Padding(
        padding: const EdgeInsets.only(bottom: 8, right: 12),
        child: Container(
          constraints: const BoxConstraints(maxWidth: 276),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(16),
            color: c.surface,
            border: Border.all(color: c.border),
            boxShadow: [
              BoxShadow(
                color: Colors.black.withValues(alpha: c.isDark ? 0.28 : 0.08),
                blurRadius: 12,
                offset: const Offset(0, 4),
              ),
            ],
          ),
          padding: const EdgeInsets.all(5),
          child: IntrinsicWidth(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Stack(
                  children: [
                    Container(
                      padding: const EdgeInsets.only(
                        left: 9,
                        top: 7,
                        bottom: 7,
                        right: 30,
                      ),
                      decoration: BoxDecoration(
                        borderRadius: BorderRadius.circular(11),
                        color: c.inputBg,
                        border: Border(
                          left: BorderSide(color: accent, width: 3.5),
                        ),
                      ),
                      constraints: const BoxConstraints(maxHeight: 100),
                      child: SingleChildScrollView(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Icon(
                                  Icons.reply_rounded,
                                  size: 12,
                                  color: accent,
                                ),
                                const SizedBox(width: 4),
                                Flexible(
                                  child: Text(
                                    displaySender,
                                    overflow: TextOverflow.ellipsis,
                                    style: GoogleFonts.exo2(
                                      fontSize: 12,
                                      color: accent,
                                      fontWeight: FontWeight.w600,
                                    ),
                                  ),
                                ),
                              ],
                            ),
                            const SizedBox(height: 3),
                            if (parsedImage != null)
                              ClipRRect(
                                borderRadius: BorderRadius.circular(8),
                                child: CachedChatImage(
                                  imageUrl: parsedImage.imageUrl,
                                  height: 56,
                                  fit: BoxFit.cover,
                                ),
                              )
                            else
                              Text(
                                quotedPreview,
                                maxLines: 3,
                                overflow: TextOverflow.ellipsis,
                                style: GoogleFonts.josefinSans(
                                  fontSize: 13,
                                  color: c.textPrimary,
                                ),
                              ),
                          ],
                        ),
                      ),
                    ),
                    Positioned(
                      right: 2,
                      top: 2,
                      child: GestureDetector(
                        onTap: onCancelReply,
                        child: Container(
                          padding: const EdgeInsets.all(4),
                          decoration: BoxDecoration(
                            color: c.surface.withValues(alpha: 0.9),
                            shape: BoxShape.circle,
                          ),
                          child: Icon(
                            Icons.close_rounded,
                            color: c.textSecondary,
                            size: 14,
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
                if (draftText.trim().isNotEmpty)
                  Padding(
                    padding: const EdgeInsets.fromLTRB(6, 6, 6, 2),
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(maxHeight: 110),
                      child: SingleChildScrollView(
                        child: Text(
                          draftText,
                          style: GoogleFonts.josefinSans(
                            color: c.textPrimary,
                            fontSize: 13.5,
                          ),
                        ),
                      ),
                    ),
                  ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class ChatInputBar extends StatelessWidget {
  final TextEditingController controller;
  final FocusNode? focusNode;
  final String hintText;
  final bool showMediaAndMention;
  final ValueChanged<String> onChanged;
  final VoidCallback onSend;
  final VoidCallback? onPickImage;
  final VoidCallback? onInsertMention;

  const ChatInputBar({
    super.key,
    required this.controller,
    required this.hintText,
    required this.onChanged,
    required this.onSend,
    this.focusNode,
    this.showMediaAndMention = true,
    this.onPickImage,
    this.onInsertMention,
  });

  @override
  Widget build(BuildContext context) {
    return ValueListenableBuilder<bool>(
      valueListenable: AppState.instance.enterToSend,
      builder: (_, enterSend, _) {
        return Padding(
          padding: const EdgeInsets.only(left: 13, right: 13, bottom: 15, top: 4),
          child: Row(
            children: [
              Expanded(
                child: ConstrainedBox(
                  constraints: const BoxConstraints(minHeight: 48, maxHeight: 110),
                  child: TextField(
                    controller: controller,
                    focusNode: focusNode,
                    onChanged: onChanged,
                    minLines: 1,
                    maxLines: 4,
                    textCapitalization: TextCapitalization.sentences,
                    keyboardType:
                        enterSend ? TextInputType.text : TextInputType.multiline,
                    textInputAction: enterSend
                        ? TextInputAction.send
                        : TextInputAction.newline,
                    onSubmitted: enterSend
                        ? (_) {
                            if (AppState.instance.hapticsEnabled.value) {
                              HapticFeedback.selectionClick();
                            }
                            onSend();
                          }
                        : null,
                    textAlignVertical: TextAlignVertical.center,
                    style: GoogleFonts.josefinSans(color: Colors.black),
                    cursorColor: Colors.teal,
                    decoration: InputDecoration(
                      isDense: true,
                      prefixIcon: (showMediaAndMention || onPickImage != null)
                          ? IconButton(
                              icon: const Icon(Icons.wallpaper_rounded),
                              color: Colors.black,
                              iconSize: 23,
                              onPressed: onPickImage,
                            )
                          : null,
                      suffixIcon: (showMediaAndMention && onInsertMention != null)
                          ? IconButton(
                              icon: const Icon(Icons.alternate_email_rounded),
                              color: Colors.black,
                              iconSize: 23,
                              onPressed: onInsertMention,
                            )
                          : null,
                      hintText: hintText,
                      hintStyle: GoogleFonts.josefinSans(
                        letterSpacing: 1.5,
                        fontSize: 13,
                        color: Colors.black,
                      ),
                      filled: true,
                      fillColor: const Color.fromARGB(189, 143, 167, 200),
                      disabledBorder: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(15),
                      ),
                      focusedBorder: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(15),
                      ),
                      enabledBorder: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(15),
                        borderSide: const BorderSide(color: Colors.transparent),
                      ),
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 7),
              Container(
                height: 50,
                width: 50,
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(25),
                  color: const Color.fromARGB(255, 59, 148, 181),
                ),
                child: IconButton(
                  onPressed: () {
                    if (AppState.instance.hapticsEnabled.value) {
                      HapticFeedback.selectionClick();
                    }
                    onSend();
                  },
                  icon: const Icon(
                    Icons.send_rounded,
                    size: 25,
                    color: Colors.white,
                  ),
                ),
              ),
            ],
          ),
        );
      },
    );
  }
}
