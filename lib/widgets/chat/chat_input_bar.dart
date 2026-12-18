import 'dart:io';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:cached_network_image/cached_network_image.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:lottie/lottie.dart';

class ChatComposeOverlay extends StatelessWidget {
  final File? selectedImage;
  final bool isUploadingImage;
  final Map<String, dynamic>? replyingToMessage;
  final String currentUserName;
  final String draftText;
  final bool isDark;
  final VoidCallback? onClearImage;
  final VoidCallback onCancelReply;

  const ChatComposeOverlay({
    super.key,
    required this.currentUserName,
    required this.draftText,
    required this.isDark,
    required this.onCancelReply,
    this.selectedImage,
    this.isUploadingImage = false,
    this.replyingToMessage,
    this.onClearImage,
  });

  @override
  Widget build(BuildContext context) {
    final hasOverlay = selectedImage != null ||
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
                'overlay_${selectedImage != null}_${replyingToMessage?['conversation_id']}_${draftText.isNotEmpty}',
              ),
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                if (selectedImage != null) _buildSelectedImagePreview(),
                if (replyingToMessage != null) _buildReplyPreview(),
                if (replyingToMessage == null && draftText.trim().isNotEmpty)
                  _buildDraftBubble(),
              ],
            )
          : const SizedBox.shrink(key: ValueKey('overlay_empty')),
    );
  }

  Widget _buildSelectedImagePreview() {
    return Align(
      alignment: Alignment.centerLeft,
      child: Padding(
        padding: const EdgeInsets.only(left: 12, bottom: 8),
        child: Container(
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(10),
            color: isDark ? kTextPrimary : Colors.black,
          ),
          padding: const EdgeInsets.all(2),
          child: Stack(
            children: [
              ClipRRect(
                borderRadius: BorderRadius.circular(10),
                child: Image.file(selectedImage!, height: 70),
              ),
              if (isUploadingImage)
                Positioned.fill(
                  child: Lottie.asset(
                    'assets/lotties/Loading_Animation_blue.json',
                  ),
                ),
              Positioned(
                right: -10,
                top: -10,
                child: IconButton(
                  icon: const Icon(Icons.close, color: Colors.white, size: 18),
                  onPressed: onClearImage,
                ),
              ),
            ],
          ),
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

  Widget _buildReplyPreview() {
    final msg = replyingToMessage!;
    final rawMsg = msg['msg']?.toString() ?? '';
    final senderName = msg['sender_name']?.toString().trim() ?? '';
    final displaySender =
        (senderName.isNotEmpty && senderName == currentUserName.trim())
            ? 'You'
            : (senderName.isNotEmpty ? senderName : 'User');

    final quotedPreview = rawMsg.contains('rpy')
        ? MessageParser.parseReplyMessage(rawMsg).replyBody
        : rawMsg;
    final parsedImage = MessageParser.parseImageMessage(quotedPreview);

    return Align(
      alignment: Alignment.centerRight,
      child: Padding(
        padding: const EdgeInsets.only(bottom: 8, right: 12),
        child: Container(
          constraints: const BoxConstraints(maxWidth: 270),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(16),
            color: const Color.fromARGB(255, 117, 149, 213),
          ),
          padding: const EdgeInsets.all(2),
          child: IntrinsicWidth(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Stack(
                  children: [
                    Container(
                      padding: const EdgeInsets.only(
                        left: 8,
                        top: 8,
                        bottom: 8,
                        right: 28,
                      ),
                      decoration: BoxDecoration(
                        borderRadius: BorderRadius.circular(15),
                        color: kDivider,
                      ),
                      constraints: const BoxConstraints(maxHeight: 105),
                      child: SingleChildScrollView(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Text(
                              displaySender,
                              overflow: TextOverflow.ellipsis,
                              style: GoogleFonts.exo2(
                                color: kTextSecondary,
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                            const SizedBox(height: 2),
                            if (parsedImage != null)
                              ClipRRect(
                                borderRadius: BorderRadius.circular(12),
                                child: CachedNetworkImage(
                                  imageUrl: parsedImage.imageUrl,
                                  height: 60,
                                  fit: BoxFit.contain,
                                ),
                              )
                            else
                              Text(
                                quotedPreview,
                                softWrap: true,
                                style: GoogleFonts.josefinSans(
                                  color: Colors.white,
                                ),
                              ),
                          ],
                        ),
                      ),
                    ),
                    Positioned(
                      right: -6,
                      top: -6,
                      child: IconButton(
                        onPressed: onCancelReply,
                        icon: const Icon(
                          Icons.close_rounded,
                          color: Colors.white,
                          size: 18,
                        ),
                      ),
                    ),
                  ],
                ),
                if (draftText.isNotEmpty)
                  Padding(
                    padding: const EdgeInsets.all(5),
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(maxHeight: 120),
                      child: SingleChildScrollView(
                        child: Text(
                          draftText,
                          style: GoogleFonts.josefinSans(color: Colors.black),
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
    this.showMediaAndMention = true,
    this.onPickImage,
    this.onInsertMention,
  });

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(left: 13, right: 13, bottom: 15, top: 4),
      child: Row(
        children: [
          Expanded(
            child: ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 48, maxHeight: 110),
              child: TextField(
                controller: controller,
                onChanged: onChanged,
                minLines: 1,
                maxLines: 4,
                textInputAction: TextInputAction.send,
                onSubmitted: (_) {
                  HapticFeedback.selectionClick();
                  onSend();
                },
                textAlignVertical: TextAlignVertical.center,
                style: GoogleFonts.josefinSans(color: Colors.black),
                cursorColor: Colors.teal,
                decoration: InputDecoration(
                  isDense: true,
                  prefixIcon: showMediaAndMention
                      ? IconButton(
                          icon: const Icon(Icons.wallpaper_rounded),
                          color: Colors.black,
                          iconSize: 23,
                          onPressed: onPickImage,
                        )
                      : null,
                  suffixIcon: showMediaAndMention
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
                HapticFeedback.selectionClick();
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
  }
}
