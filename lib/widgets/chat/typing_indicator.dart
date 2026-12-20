import 'dart:math' as math;

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

class TypingIndicator extends StatefulWidget {
  final bool isTyping;
  final String? label;
  final String? avatarUrl;
  final String? avatarAsset;
  final List<String> avatarSources;

  const TypingIndicator({
    super.key,
    required this.isTyping,
    this.label,
    this.avatarUrl,
    this.avatarAsset,
    this.avatarSources = const [],
  });

  @override
  State<TypingIndicator> createState() => _TypingIndicatorState();
}

class _TypingIndicatorState extends State<TypingIndicator>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller;

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1200),
    );
    _controller.repeat();
  }

  @override
  void didUpdateWidget(covariant TypingIndicator oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!_controller.isAnimating) {
      _controller.repeat();
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final accent = c.isDark ? kPendingBubbleColor : kPrimaryVariant;
    final show = widget.isTyping;

    return AnimatedSwitcher(
      duration: const Duration(milliseconds: 260),
      switchInCurve: Curves.easeOutBack,
      switchOutCurve: Curves.easeInCubic,
      transitionBuilder: (child, anim) => FadeTransition(
        opacity: anim,
        child: SizeTransition(
          sizeFactor: anim,
          axisAlignment: 1,
          child: SlideTransition(
            position: Tween<Offset>(
              begin: const Offset(0, 0.55),
              end: Offset.zero,
            ).animate(anim),
            child: child,
          ),
        ),
      ),
      child: show
          ? Padding(
              key: const ValueKey('typing_on'),
              padding: const EdgeInsets.only(left: 22, right: 16),
              child: Align(
                alignment: Alignment.bottomLeft,
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.end,
                  children: [
                    ..._buildAvatarStack(context, c),
                    AnimatedBuilder(
                      animation: _controller,
                      builder: (_, _) {
                        final bob =
                            math.sin(_controller.value * 2 * math.pi) * 1.4;
                        // Quick blink near the end of the cycle
                        final isBlinking = _controller.value > 0.88 &&
                            _controller.value < 0.95;
                        return Transform.translate(
                          offset: Offset(0, bob.clamp(-1.5, 0.5)),
                          child: CustomPaint(
                            size: const Size(38, 28),
                            painter: _SnapchatPeekPainter(
                              headColor: accent,
                              visorColor:
                                  c.isDark ? kBackground : Colors.white,
                              eyeColor:
                                  c.isDark ? kTextPrimary : kPrimaryVariant,
                              isBlinking: isBlinking,
                            ),
                          ),
                        );
                      },
                    ),
                    const SizedBox(width: 8),
                    Padding(
                      padding: const EdgeInsets.only(bottom: 7),
                      child: AnimatedBuilder(
                        animation: _controller,
                        builder: (_, _) {
                          return Row(
                            mainAxisSize: MainAxisSize.min,
                            children: List.generate(3, (index) {
                              final phase =
                                  (_controller.value - index * 0.16) % 1.0;
                              final wave = math.sin(phase * 2 * math.pi);
                              final lift = wave > 0 ? -wave * 2.2 : 0.0;
                              final opacity =
                                  0.35 + (wave > 0 ? wave * 0.65 : 0);

                              return Padding(
                                padding: EdgeInsets.only(
                                  right: index < 2 ? 3.5 : 0,
                                ),
                                child: Transform.translate(
                                  offset: Offset(0, lift),
                                  child: Opacity(
                                    opacity: opacity.clamp(0.35, 1.0),
                                    child: Container(
                                      width: 4.5,
                                      height: 4.5,
                                      decoration: BoxDecoration(
                                        color: accent,
                                        shape: BoxShape.circle,
                                      ),
                                    ),
                                  ),
                                ),
                              );
                            }),
                          );
                        },
                      ),
                    ),
                  ],
                ),
              ),
            )
          : const SizedBox.shrink(key: ValueKey('typing_off')),
    );
  }

  List<Widget> _buildAvatarStack(BuildContext context, AppThemeColors c) {
    final sources = <String>[
      ...widget.avatarSources.where((s) => s.trim().isNotEmpty),
    ];
    if (sources.isEmpty) {
      if (widget.avatarUrl != null && widget.avatarUrl!.isNotEmpty) {
        sources.add(widget.avatarUrl!);
      } else if (widget.avatarAsset != null && widget.avatarAsset!.isNotEmpty) {
        sources.add('asset:${widget.avatarAsset!}');
      }
    }
    if (sources.isEmpty) return const [];

    final visible = sources.take(8).toList();
    const double avatarSize = 18;
    const double step = 11.5;
    final double totalWidth = avatarSize + (visible.length - 1) * step;
    final ringColor = c.isDark ? kBackground : const Color(0xFFEEF3FA);

    return [
      Padding(
        padding: const EdgeInsets.only(bottom: 4),
        child: SizedBox(
          width: totalWidth,
          height: avatarSize,
          child: Stack(
            clipBehavior: Clip.none,
            children: [
              for (int i = 0; i < visible.length; i++)
                Positioned(
                  left: i * step,
                  child: Container(
                    width: avatarSize,
                    height: avatarSize,
                    padding: const EdgeInsets.all(1.3),
                    decoration: BoxDecoration(
                      color: ringColor,
                      shape: BoxShape.circle,
                    ),
                    child: visible[i].startsWith('asset:')
                        ? ClipOval(
                            child: Container(
                              color: Colors.white,
                              padding: const EdgeInsets.all(1.5),
                              child: Image.asset(
                                visible[i].substring(6),
                                fit: BoxFit.contain,
                              ),
                            ),
                          )
                        : UserAvatar(
                            imageUrl: visible[i],
                            size: avatarSize - 2.6,
                            borderRadius: (avatarSize - 2.6) / 2,
                          ),
                  ),
                ),
            ],
          ),
        ),
      ),
      const SizedBox(width: 6),
    ];
  }
}

class _SnapchatPeekPainter extends CustomPainter {
  final Color headColor;
  final Color visorColor;
  final Color eyeColor;
  final bool isBlinking;

  const _SnapchatPeekPainter({
    required this.headColor,
    required this.visorColor,
    required this.eyeColor,
    required this.isBlinking,
  });

  @override
  void paint(Canvas canvas, Size size) {
    canvas.save();
    canvas.scale(size.width / 38.0, size.height / 28.0);
    const double w = 38.0;
    const double h = 28.0;

    final headPaint = Paint()..color = headColor;
    final visorPaint = Paint()..color = visorColor;
    final eyePaint = Paint()..color = eyeColor;

    // Dome head peeking from bottom edge
    const headRect = Rect.fromLTWH(5, 2, w - 10, h + 12);
    canvas.drawRRect(
      RRect.fromRectAndRadius(headRect, const Radius.circular(14)),
      headPaint,
    );

    // Visor / face cutout
    const faceRect = Rect.fromLTWH(9, 7, w - 18, 15);
    canvas.drawRRect(
      RRect.fromRectAndRadius(faceRect, const Radius.circular(8)),
      visorPaint,
    );

    // Expressive eyes
    if (isBlinking) {
      final blinkPaint = Paint()
        ..color = eyeColor
        ..strokeWidth = 1.6
        ..strokeCap = StrokeCap.round;
      canvas.drawLine(const Offset(13.5, 14), const Offset(16.5, 14), blinkPaint);
      canvas.drawLine(const Offset(21.5, 14), const Offset(24.5, 14), blinkPaint);
    } else {
      canvas.drawCircle(const Offset(15, 14), 1.8, eyePaint);
      canvas.drawCircle(const Offset(23, 14), 1.8, eyePaint);
    }

    // Two little hands resting on the bottom edge
    final handLeft = RRect.fromRectAndRadius(
      const Rect.fromLTWH(2, h - 6, 8, 6),
      const Radius.circular(3),
    );
    final handRight = RRect.fromRectAndRadius(
      const Rect.fromLTWH(w - 10, h - 6, 8, 6),
      const Radius.circular(3),
    );
    canvas.drawRRect(handLeft, headPaint);
    canvas.drawRRect(handRight, headPaint);
    canvas.restore();
  }

  @override
  bool shouldRepaint(covariant _SnapchatPeekPainter oldDelegate) =>
      oldDelegate.isBlinking != isBlinking ||
      oldDelegate.headColor != headColor ||
      oldDelegate.visorColor != visorColor;
}

class AppBarTypingText extends StatefulWidget {
  final String text;
  final Color color;
  final double fontSize;

  const AppBarTypingText({
    super.key,
    this.text = 'typing',
    this.color = const Color(0xFF4ADE80),
    this.fontSize = 11.5,
  });

  @override
  State<AppBarTypingText> createState() => _AppBarTypingTextState();
}

class _AppBarTypingTextState extends State<AppBarTypingText>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller;

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 900),
    )..repeat(reverse: true);
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: _controller,
      builder: (_, _) {
        final dotCount = (_controller.value * 3).floor() + 1;
        final dots = '.' * dotCount.clamp(1, 3);
        final pulse = 0.55 + _controller.value * 0.45;
        return Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Opacity(
              opacity: pulse,
              child: Container(
                width: 6,
                height: 6,
                decoration: BoxDecoration(
                  color: widget.color,
                  shape: BoxShape.circle,
                ),
              ),
            ),
            const SizedBox(width: 5),
            Flexible(
              child: Text(
                '${widget.text}$dots',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: GoogleFonts.josefinSans(
                  fontSize: widget.fontSize,
                  color: widget.color,
                  fontWeight: FontWeight.w600,
                  letterSpacing: 0.2,
                ),
              ),
            ),
          ],
        );
      },
    );
  }
}
