import 'dart:async';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/widgets/cached_chat_image.dart';
import 'package:aera/widgets/local_image_preview.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:image_picker/image_picker.dart';
import 'package:lottie/lottie.dart';
import 'package:path_provider/path_provider.dart';
import 'package:permission_handler/permission_handler.dart';
import 'package:record/record.dart';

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
      alignment: Alignment.centerLeft,
      child: Padding(
        padding: const EdgeInsets.only(left: 14, right: 32, bottom: 7),
        child: Container(
          constraints: const BoxConstraints(maxWidth: 320, minWidth: 160),
          decoration: BoxDecoration(
            color: c.surface,
            borderRadius: const BorderRadius.only(
              topLeft: Radius.circular(16),
              topRight: Radius.circular(16),
              bottomRight: Radius.circular(16),
              bottomLeft: Radius.circular(5),
            ),
            border: Border.all(color: c.border),
          ),
          padding: const EdgeInsets.fromLTRB(12, 9, 10, 9),
          child: IntrinsicWidth(
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Container(
                  width: 3.5,
                  height: parsedImage != null ? 44 : 36,
                  decoration: BoxDecoration(
                    color: accent,
                    borderRadius: BorderRadius.circular(2),
                  ),
                ),
                const SizedBox(width: 10),
                if (parsedImage != null) ...[
                  ClipRRect(
                    borderRadius: BorderRadius.circular(8),
                    child: CachedChatImage(
                      imageUrl: parsedImage.imageUrl,
                      width: 44,
                      height: 44,
                      fit: BoxFit.cover,
                    ),
                  ),
                  const SizedBox(width: 10),
                ],
                Flexible(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Text(
                        displaySender,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: GoogleFonts.exo2(
                          fontSize: 12.5,
                          color: accent,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      const SizedBox(height: 2),
                      Text(
                        parsedImage != null
                            ? (parsedImage.caption.isNotEmpty
                                ? parsedImage.caption
                                : 'Photo')
                            : quotedPreview,
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        style: GoogleFonts.josefinSans(
                          fontSize: 13.5,
                          color: c.textSecondary,
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(width: 12),
                GestureDetector(
                  onTap: onCancelReply,
                  child: Padding(
                    padding: const EdgeInsets.all(3),
                    child: Icon(
                      Icons.close_rounded,
                      color: c.textSecondary,
                      size: 18,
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

typedef SendVoiceNoteCallback = Future<void> Function(
  Uint8List bytes,
  String extension,
  int durationSeconds,
  List<int> waveform,
);

class ChatInputBar extends StatefulWidget {
  final TextEditingController controller;
  final FocusNode? focusNode;
  final String hintText;
  final bool showMediaAndMention;
  final ValueChanged<String> onChanged;
  final VoidCallback onSend;
  final VoidCallback? onLongPressSend;
  final VoidCallback? onPickImage;
  final VoidCallback? onInsertMention;
  final SendVoiceNoteCallback? onSendVoiceNote;

  const ChatInputBar({
    super.key,
    required this.controller,
    required this.hintText,
    required this.onChanged,
    required this.onSend,
    this.onLongPressSend,
    this.focusNode,
    this.showMediaAndMention = true,
    this.onPickImage,
    this.onInsertMention,
    this.onSendVoiceNote,
  });

  @override
  State<ChatInputBar> createState() => _ChatInputBarState();
}

class _ChatInputBarState extends State<ChatInputBar> {
  static const int _maxRecordSeconds = 120;

  AudioRecorder? _recorder;
  StreamSubscription<Amplitude>? _ampSub;
  Timer? _recordTimer;

  bool _isRecording = false;
  bool _isUploadingVoice = false;
  int _recordSeconds = 0;
  final List<int> _waveformSamples = [];
  String _currentExt = 'm4a';
  bool _hasText = false;

  @override
  void initState() {
    super.initState();
    _hasText = widget.controller.text.trim().isNotEmpty;
    widget.controller.addListener(_syncHasText);
  }

  @override
  void didUpdateWidget(covariant ChatInputBar oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.controller != widget.controller) {
      oldWidget.controller.removeListener(_syncHasText);
      widget.controller.addListener(_syncHasText);
      _hasText = widget.controller.text.trim().isNotEmpty;
    }
  }

  @override
  void dispose() {
    widget.controller.removeListener(_syncHasText);
    _recordTimer?.cancel();
    _ampSub?.cancel();
    _recorder?.dispose();
    super.dispose();
  }

  void _syncHasText() {
    final next = widget.controller.text.trim().isNotEmpty;
    if (next != _hasText && mounted) {
      setState(() => _hasText = next);
    }
  }

  Future<void> _startRecording() async {
    if (widget.onSendVoiceNote == null || _isRecording || _isUploadingVoice) {
      return;
    }
    if (!kIsWeb) {
      final status = await Permission.microphone.request();
      if (!status.isGranted) {
        if (!mounted) return;
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Microphone permission is required for voice notes'),
            duration: Duration(seconds: 2),
          ),
        );
        return;
      }
    }

    try {
      final recorder = _recorder ??= AudioRecorder();
      final permitted = await recorder.hasPermission();
      if (!permitted) return;

      String path = '';
      if (kIsWeb) {
        _currentExt = 'webm';
      } else {
        _currentExt = 'm4a';
        final dir = await getTemporaryDirectory();
        path =
            '${dir.path}/aera_voice_${DateTime.now().millisecondsSinceEpoch}.m4a';
      }

      await recorder.start(
        RecordConfig(
          encoder: kIsWeb ? AudioEncoder.opus : AudioEncoder.aacLc,
          bitRate: 32000,
          sampleRate: 16000,
          numChannels: 1,
        ),
        path: path,
      );

      if (AppState.instance.hapticsEnabled.value) {
        HapticFeedback.mediumImpact();
      }

      _waveformSamples.clear();
      _recordSeconds = 0;

      _ampSub?.cancel();
      _ampSub = recorder
          .onAmplitudeChanged(const Duration(milliseconds: 140))
          .listen((amp) {
        if (!mounted || !_isRecording) return;
        // Convert dBFS (-60..0) into a normalized 12..100 bar height.
        final norm = (((amp.current + 50.0) / 50.0) * 88.0 + 12.0)
            .round()
            .clamp(12, 100);
        setState(() {
          _waveformSamples.add(norm);
        });
      });

      _recordTimer?.cancel();
      _recordTimer = Timer.periodic(const Duration(seconds: 1), (_) {
        if (!mounted) return;
        setState(() => _recordSeconds += 1);
        if (_recordSeconds >= _maxRecordSeconds) {
          _stopAndSendRecording();
        }
      });

      if (mounted) {
        setState(() => _isRecording = true);
      }
    } catch (_) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Could not start voice recording'),
          duration: Duration(seconds: 2),
        ),
      );
    }
  }

  Future<void> _cancelRecording() async {
    _recordTimer?.cancel();
    _ampSub?.cancel();
    try {
      await _recorder?.cancel();
    } catch (_) {}
    if (!mounted) return;
    HapticFeedback.lightImpact();
    setState(() {
      _isRecording = false;
      _recordSeconds = 0;
      _waveformSamples.clear();
    });
  }

  Future<void> _stopAndSendRecording() async {
    if (!_isRecording || widget.onSendVoiceNote == null) return;
    _recordTimer?.cancel();
    _ampSub?.cancel();

    final duration = _recordSeconds < 1 ? 1 : _recordSeconds;
    final rawSamples = List<int>.from(_waveformSamples);

    setState(() {
      _isRecording = false;
      _isUploadingVoice = true;
    });

    try {
      final path = await _recorder?.stop();
      if (path == null || path.isEmpty) {
        throw Exception('No recording path returned');
      }
      final bytes = await XFile(path).readAsBytes();
      if (bytes.isEmpty) {
        throw Exception('Recording was empty');
      }

      // Downsample waveform to 22 clean bars to keep message payload tiny.
      final compactWf = _downsampleWaveform(rawSamples, 22);
      await widget.onSendVoiceNote!(bytes, _currentExt, duration, compactWf);
    } catch (_) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Failed to send voice note'),
            duration: Duration(seconds: 2),
          ),
        );
      }
    } finally {
      if (mounted) {
        setState(() {
          _isUploadingVoice = false;
          _recordSeconds = 0;
          _waveformSamples.clear();
        });
      }
    }
  }

  List<int> _downsampleWaveform(List<int> input, int targetCount) {
    if (input.isEmpty) {
      return List<int>.filled(targetCount, 28);
    }
    if (input.length <= targetCount) {
      return input;
    }
    final out = <int>[];
    for (int i = 0; i < targetCount; i++) {
      final start = (i * input.length / targetCount).floor();
      final end = ((i + 1) * input.length / targetCount)
          .ceil()
          .clamp(start + 1, input.length);
      var sum = 0;
      for (int j = start; j < end; j++) {
        sum += input[j];
      }
      out.add((sum / (end - start)).round().clamp(12, 100));
    }
    return out;
  }

  Widget _buildRecordingBar(BuildContext context, AppThemeColors c) {
    final pillBg = c.isDark
        ? (c.isAmoled ? const Color(0xFF161616) : const Color(0xFF17223B))
        : const Color(0xFFF3ECE0).withValues(alpha: 0.96);
    final fg = c.isDark ? Colors.white : const Color(0xFF231A13);
    final barColor = c.isDark
        ? (c.isAmoled ? Colors.white : kAccent)
        : kLightAppBar;

    final visibleSamples = _waveformSamples.length > 20
        ? _waveformSamples.sublist(_waveformSamples.length - 20)
        : _waveformSamples;

    return Padding(
      padding: const EdgeInsets.only(left: 13, right: 13, bottom: 15, top: 4),
      child: Row(
        children: [
          Expanded(
            child: Container(
              height: 48,
              padding: const EdgeInsets.symmetric(horizontal: 10),
              decoration: BoxDecoration(
                color: pillBg,
                borderRadius: BorderRadius.circular(24),
                border: Border.all(
                  color: c.isDark
                      ? Colors.white.withValues(alpha: 0.08)
                      : kLightBorder.withValues(alpha: 0.85),
                ),
              ),
              child: Row(
                children: [
                  IconButton(
                    padding: EdgeInsets.zero,
                    constraints: const BoxConstraints(
                      minWidth: 32,
                      minHeight: 32,
                    ),
                    icon: Icon(
                      Icons.delete_outline_rounded,
                      size: 21,
                      color: const Color(0xFFD96B6B),
                    ),
                    onPressed: _cancelRecording,
                  ),
                  const SizedBox(width: 4),
                  Container(
                    width: 8,
                    height: 8,
                    decoration: const BoxDecoration(
                      color: Color(0xFFEF4444),
                      shape: BoxShape.circle,
                    ),
                  ),
                  const SizedBox(width: 8),
                  Text(
                    MessageParser.formatDuration(_recordSeconds),
                    style: GoogleFonts.exo2(
                      fontSize: 13.5,
                      fontWeight: FontWeight.w600,
                      color: fg,
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: SizedBox(
                      height: 24,
                      child: Row(
                        mainAxisAlignment: MainAxisAlignment.end,
                        crossAxisAlignment: CrossAxisAlignment.center,
                        children: List.generate(20, (i) {
                          final sampleIdx = i - (20 - visibleSamples.length);
                          final h = sampleIdx >= 0
                              ? (visibleSamples[sampleIdx] / 100.0) * 22.0
                              : 4.0;
                          return Container(
                            width: 2.5,
                            height: h.clamp(4.0, 22.0),
                            margin: const EdgeInsets.symmetric(horizontal: 1.4),
                            decoration: BoxDecoration(
                              color: sampleIdx >= 0
                                  ? barColor
                                  : barColor.withValues(alpha: 0.28),
                              borderRadius: BorderRadius.circular(2),
                            ),
                          );
                        }),
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(width: 7),
          Container(
            height: 50,
            width: 50,
            decoration: BoxDecoration(
              borderRadius: BorderRadius.circular(25),
              color: c.isDark
                  ? (c.isAmoled
                      ? kAmoledButtonBg
                      : const Color.fromARGB(255, 59, 148, 181))
                  : kLightAppBar,
            ),
            child: IconButton(
              onPressed: _stopAndSendRecording,
              icon: Icon(
                Icons.send_rounded,
                size: 24,
                color: c.isDark ? Colors.white : const Color(0xFFFAF6F0),
              ),
            ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    if (_isRecording) {
      return _buildRecordingBar(context, c);
    }

    final showMic = widget.onSendVoiceNote != null &&
        !_hasText &&
        !_isUploadingVoice;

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
                    controller: widget.controller,
                    focusNode: widget.focusNode,
                    onChanged: widget.onChanged,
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
                            widget.onSend();
                          }
                        : null,
                    textAlignVertical: TextAlignVertical.center,
                    style: GoogleFonts.josefinSans(
                      color: c.isAmoled ? kAmoledTextPrimary : Colors.black,
                    ),
                    cursorColor: c.isAmoled ? kAccent : Colors.teal,
                    decoration: InputDecoration(
                      isDense: true,
                      prefixIcon:
                          (widget.showMediaAndMention || widget.onPickImage != null)
                              ? IconButton(
                                  icon: const Icon(Icons.wallpaper_rounded),
                                  color: c.isAmoled
                                      ? kAmoledTextSecondary
                                      : Colors.black,
                                  iconSize: 23,
                                  onPressed: widget.onPickImage,
                                )
                              : null,
                      suffixIcon: (widget.showMediaAndMention &&
                              widget.onInsertMention != null)
                          ? IconButton(
                              icon: const Icon(Icons.alternate_email_rounded),
                              color: c.isAmoled
                                  ? kAmoledTextSecondary
                                  : Colors.black,
                              iconSize: 23,
                              onPressed: widget.onInsertMention,
                            )
                          : null,
                      hintText: widget.hintText,
                      hintStyle: GoogleFonts.josefinSans(
                        letterSpacing: 1.5,
                        fontSize: 13,
                        color: c.isAmoled
                            ? kAmoledTextSecondary
                            : Colors.black,
                      ),
                      filled: true,
                      fillColor: c.isDark
                          ? (c.isAmoled
                              ? const Color(0xFF161616)
                              : const Color.fromARGB(189, 143, 167, 200))
                          : const Color(0xFFF3ECE0).withValues(alpha: 0.94),
                      disabledBorder: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(15),
                        borderSide: BorderSide(
                          color: c.isDark
                              ? Colors.transparent
                              : kLightBorder.withValues(alpha: 0.8),
                        ),
                      ),
                      focusedBorder: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(15),
                        borderSide: BorderSide(
                          color: c.isDark
                              ? Colors.transparent
                              : kLightAppBar.withValues(alpha: 0.55),
                          width: 1.2,
                        ),
                      ),
                      enabledBorder: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(15),
                        borderSide: BorderSide(
                          color: c.isDark
                              ? Colors.transparent
                              : kLightBorder.withValues(alpha: 0.8),
                        ),
                      ),
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 7),
              GestureDetector(
                onLongPress: (showMic || widget.onLongPressSend == null)
                    ? null
                    : () {
                        HapticFeedback.mediumImpact();
                        widget.onLongPressSend!();
                      },
                child: Container(
                  height: 50,
                  width: 50,
                  decoration: BoxDecoration(
                    borderRadius: BorderRadius.circular(25),
                    color: c.isDark
                        ? (c.isAmoled
                            ? kAmoledButtonBg
                            : const Color.fromARGB(255, 59, 148, 181))
                        : kLightAppBar,
                  ),
                  child: _isUploadingVoice
                      ? Padding(
                          padding: const EdgeInsets.all(14),
                          child: CircularProgressIndicator(
                            strokeWidth: 2.2,
                            valueColor: AlwaysStoppedAnimation<Color>(
                              c.isDark ? Colors.white : const Color(0xFFFAF6F0),
                            ),
                          ),
                        )
                      : IconButton(
                          onPressed: () {
                            if (AppState.instance.hapticsEnabled.value) {
                              HapticFeedback.selectionClick();
                            }
                            if (showMic) {
                              _startRecording();
                            } else {
                              widget.onSend();
                            }
                          },
                          icon: AnimatedSwitcher(
                            duration: const Duration(milliseconds: 150),
                            child: Icon(
                              showMic ? Icons.mic_rounded : Icons.send_rounded,
                              key: ValueKey(showMic ? 'mic' : 'send'),
                              size: 24,
                              color: c.isDark
                                  ? Colors.white
                                  : const Color(0xFFFAF6F0),
                            ),
                          ),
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
