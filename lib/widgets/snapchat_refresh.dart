import 'dart:async';
import 'dart:math' as math;

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

class SnapchatStyleRefresh extends StatefulWidget {
  final Future<void> Function() onRefresh;
  final Widget child;

  const SnapchatStyleRefresh({
    super.key,
    required this.onRefresh,
    required this.child,
  });

  @override
  State<SnapchatStyleRefresh> createState() => _SnapchatStyleRefreshState();
}

class _SnapchatStyleRefreshState extends State<SnapchatStyleRefresh>
    with SingleTickerProviderStateMixin {
  static const double _triggerExtent = 82.0;
  static const double _maxExtent = 122.0;

  late final AnimationController _animController;
  Timer? _holdHapticTimer;
  int _holdStep = 0;
  double _pullExtent = 0.0;
  bool _armed = false;
  bool _isRefreshing = false;
  bool _justCompleted = false;

  @override
  void initState() {
    super.initState();
    _animController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1400),
    );
  }

  @override
  void dispose() {
    _stopHoldHaptics();
    _animController.dispose();
    super.dispose();
  }

  void _startHoldHapticsIfNeeded() {
    if (!_animController.isAnimating) {
      _animController.repeat();
    }
    if (!AppState.instance.hapticsEnabled.value) return;
    if (_holdHapticTimer != null || _isRefreshing || _justCompleted) return;
    _holdStep = 0;
    _scheduleNextHoldPulse();
  }

  void _scheduleNextHoldPulse() {
    _holdHapticTimer?.cancel();
    if (!mounted ||
        _isRefreshing ||
        _justCompleted ||
        _pullExtent < 18.0 ||
        !AppState.instance.hapticsEnabled.value) {
      _holdHapticTimer = null;
      return;
    }

    final progress = (_pullExtent / _triggerExtent).clamp(0.0, 1.0);
    final holdFactor = (_holdStep / 10.0).clamp(0.0, 1.0);
    final intensity = (progress * 0.55 + holdFactor * 0.45).clamp(0.0, 1.0);

    // Gradually speed up cadence from 190ms down to 65ms
    final intervalMs = (190 - (intensity * 125)).round().clamp(65, 190);

    _holdHapticTimer = Timer(Duration(milliseconds: intervalMs), () {
      if (!mounted || _isRefreshing || _justCompleted || _pullExtent < 18.0) {
        _holdHapticTimer = null;
        return;
      }
      _holdStep++;
      if (intensity < 0.3) {
        HapticFeedback.selectionClick();
      } else if (intensity < 0.55) {
        HapticFeedback.lightImpact();
      } else if (intensity < 0.8) {
        HapticFeedback.mediumImpact();
      } else {
        HapticFeedback.heavyImpact();
      }
      _scheduleNextHoldPulse();
    });
  }

  void _stopHoldHaptics() {
    _holdHapticTimer?.cancel();
    _holdHapticTimer = null;
    _holdStep = 0;
    if (!_isRefreshing && _animController.isAnimating) {
      _animController.stop();
      _animController.reset();
    }
  }

  Future<void> _triggerRefresh() async {
    if (_isRefreshing) return;
    _stopHoldHaptics();
    if (AppState.instance.hapticsEnabled.value) {
      HapticFeedback.heavyImpact();
    }
    setState(() {
      _isRefreshing = true;
      _justCompleted = false;
      _pullExtent = _triggerExtent;
    });
    _animController.repeat();

    try {
      await widget.onRefresh();
    } finally {
      if (mounted) {
        _animController.stop();
        setState(() {
          _isRefreshing = false;
          _justCompleted = true;
        });
        await Future.delayed(const Duration(milliseconds: 380));
        if (mounted) {
          _animController.reset();
          setState(() {
            _justCompleted = false;
            _armed = false;
            _pullExtent = 0.0;
          });
        }
      }
    }
  }

  bool _onScrollNotification(ScrollNotification notification) {
    if (_isRefreshing || _justCompleted) return false;

    if (notification is ScrollUpdateNotification) {
      final pixels = notification.metrics.pixels;
      if (pixels < 0) {
        final next = (-pixels).clamp(0.0, _maxExtent);
        final nextArmed = next >= _triggerExtent;
        if (nextArmed && !_armed && AppState.instance.hapticsEnabled.value) {
          HapticFeedback.heavyImpact();
        }
        setState(() {
          _pullExtent = next;
          _armed = nextArmed;
        });
        if (next >= 18.0) {
          _startHoldHapticsIfNeeded();
        } else {
          _stopHoldHaptics();
        }
      } else if (_pullExtent > 0) {
        _stopHoldHaptics();
        setState(() {
          _pullExtent = 0.0;
          _armed = false;
        });
      }
    } else if (notification is OverscrollNotification) {
      if (notification.overscroll < 0) {
        final next =
            (_pullExtent - notification.overscroll * 0.6).clamp(0.0, _maxExtent);
        final nextArmed = next >= _triggerExtent;
        if (nextArmed && !_armed && AppState.instance.hapticsEnabled.value) {
          HapticFeedback.heavyImpact();
        }
        setState(() {
          _pullExtent = next;
          _armed = nextArmed;
        });
        if (next >= 18.0) {
          _startHoldHapticsIfNeeded();
        }
      }
    } else if (notification is ScrollEndNotification) {
      _stopHoldHaptics();
      if (_armed) {
        _triggerRefresh();
      } else if (_pullExtent > 0) {
        setState(() {
          _pullExtent = 0.0;
          _armed = false;
        });
      }
    }
    return false;
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final progress = (_pullExtent / _triggerExtent).clamp(0.0, 1.0);
    final headerHeight =
        (_isRefreshing || _justCompleted) ? _triggerExtent : _pullExtent;
    final accent = c.isDark ? kPendingBubbleColor : kPrimaryVariant;

    final statusText = _justCompleted
        ? 'Updated'
        : (_isRefreshing
            ? 'Syncing...'
            : (_armed ? 'Release!' : 'Pull to refresh'));

    return NotificationListener<ScrollNotification>(
      onNotification: _onScrollNotification,
      child: Column(
        children: [
          AnimatedContainer(
            duration: Duration(
              milliseconds:
                  _isRefreshing || _justCompleted || _pullExtent == 0 ? 250 : 0,
            ),
            curve: Curves.easeOutCubic,
            height: headerHeight,
            width: double.infinity,
            clipBehavior: Clip.hardEdge,
            decoration: BoxDecoration(
              gradient: headerHeight > 4
                  ? LinearGradient(
                      begin: Alignment.topCenter,
                      end: Alignment.bottomCenter,
                      colors: [
                        (_justCompleted
                                ? const Color(0xFF4ADE80)
                                : (_armed || _isRefreshing
                                    ? kAccentVariant
                                    : accent))
                            .withValues(alpha: 0.26 * progress),
                        Colors.transparent,
                      ],
                    )
                  : null,
            ),
            child: headerHeight <= 4
                ? const SizedBox.shrink()
                : FittedBox(
                    fit: BoxFit.scaleDown,
                    child: Padding(
                      padding: const EdgeInsets.symmetric(vertical: 5),
                      child: AnimatedBuilder(
                        animation: _animController,
                        builder: (_, _) {
                          final t = _animController.value;
                          final holdIntensity = _pullExtent >= 18.0 &&
                                  !_isRefreshing &&
                                  !_justCompleted
                              ? (progress * 0.55 +
                                      (_holdStep / 10.0).clamp(0.0, 1.0) * 0.45)
                                  .clamp(0.0, 1.0)
                              : 0.0;
                          final shakeX = holdIntensity > 0
                              ? math.sin(t * 28 * math.pi) *
                                  (0.8 + holdIntensity * 2.6)
                              : 0.0;
                          final shakeY = holdIntensity > 0
                              ? math.cos(t * 22 * math.pi) *
                                  (0.5 + holdIntensity * 1.6)
                              : 0.0;
                          final shakeAngle = holdIntensity > 0
                              ? math.sin(t * 24 * math.pi) *
                                  (0.02 + holdIntensity * 0.06)
                              : 0.0;

                          final hoverX = _isRefreshing
                              ? math.sin(t * 2 * math.pi) * 5.0
                              : shakeX;
                          final hoverY = _isRefreshing
                              ? math.sin(t * 4 * math.pi) * 2.5
                              : (_justCompleted
                                  ? -2.0
                                  : (1 - progress) * 10.0 + shakeY);
                          final tilt = _isRefreshing
                              ? math.cos(t * 2 * math.pi) * 0.09
                              : shakeAngle;

                          return Column(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Transform.translate(
                                offset: Offset(hoverX, hoverY),
                                child: Transform.rotate(
                                  angle: tilt,
                                  child: CustomPaint(
                                    size: const Size(88, 48),
                                    painter: _SnapchatBuddyPainter(
                                      bodyColor: accent,
                                      visorColor:
                                          c.isDark ? kBackground : Colors.white,
                                      eyeColor: c.isDark
                                          ? kTextPrimary
                                          : kPrimaryVariant,
                                      sparkColor: _justCompleted
                                          ? const Color(0xFF4ADE80)
                                          : kAccentVariant,
                                      progress: progress,
                                      isArmed: _armed,
                                      isRefreshing: _isRefreshing,
                                      justCompleted: _justCompleted,
                                      animValue: t,
                                    ),
                                  ),
                                ),
                              ),
                              const SizedBox(height: 2),
                              AnimatedSwitcher(
                                duration: const Duration(milliseconds: 140),
                                child: Text(
                                  statusText,
                                  key: ValueKey(statusText),
                                  style: GoogleFonts.spaceGrotesk(
                                    fontSize: 10.5,
                                    fontWeight: FontWeight.w600,
                                    letterSpacing: 0.35,
                                    color: _justCompleted
                                        ? const Color(0xFF4ADE80)
                                        : (_armed || _isRefreshing
                                            ? kAccentVariant
                                            : c.textSecondary),
                                  ),
                                ),
                              ),
                            ],
                          );
                        },
                      ),
                    ),
                  ),
          ),
          Expanded(child: widget.child),
        ],
      ),
    );
  }
}

class _SnapchatBuddyPainter extends CustomPainter {
  final Color bodyColor;
  final Color visorColor;
  final Color eyeColor;
  final Color sparkColor;
  final double progress;
  final bool isArmed;
  final bool isRefreshing;
  final bool justCompleted;
  final double animValue;

  const _SnapchatBuddyPainter({
    required this.bodyColor,
    required this.visorColor,
    required this.eyeColor,
    required this.sparkColor,
    required this.progress,
    required this.isArmed,
    required this.isRefreshing,
    required this.justCompleted,
    required this.animValue,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final w = size.width;
    final h = size.height;
    final cx = w / 2;
    final cy = h * 0.56;

    // Highlighted dual-layer aurora glow when armed, refreshing, or completed
    if (isArmed || isRefreshing || justCompleted) {
      final outerHalo = Paint()
        ..color = sparkColor.withValues(alpha: justCompleted ? 0.42 : 0.34)
        ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 16);
      canvas.drawCircle(Offset(cx, cy), 22, outerHalo);

      final innerHalo = Paint()
        ..color = kAccent.withValues(alpha: 0.45)
        ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 7);
      canvas.drawCircle(Offset(cx, cy), 14, innerHalo);
    }

    // Orbiting cosmic particles while refreshing
    if (isRefreshing) {
      for (int i = 0; i < 4; i++) {
        final angle = (animValue * 2 * math.pi) + (i * math.pi / 2);
        final ox = cx + math.cos(angle) * 26;
        final oy = cy + math.sin(angle) * 11;
        canvas.drawCircle(
          Offset(ox, oy),
          i.isEven ? 2.2 : 1.5,
          Paint()..color = sparkColor.withValues(alpha: 0.75),
        );
      }
    } else if (isArmed && !justCompleted) {
      canvas.drawCircle(Offset(cx - 24, cy - 6), 2.1, Paint()..color = sparkColor);
      canvas.drawCircle(Offset(cx + 24, cy - 6), 2.1, Paint()..color = sparkColor);
    }

    // Thruster flame underneath while syncing
    if (isRefreshing) {
      final flameLen = 6.0 + 4.0 * math.sin(animValue * 8 * math.pi).abs();
      final flame = Path()
        ..moveTo(cx - 5, cy + 12)
        ..lineTo(cx, cy + 12 + flameLen)
        ..lineTo(cx + 5, cy + 12)
        ..close();
      canvas.drawPath(
        flame,
        Paint()..color = sparkColor.withValues(alpha: 0.85),
      );
    }

    // Waving hands when armed or refreshing
    if (isArmed || isRefreshing || justCompleted) {
      final wave = isRefreshing ? math.sin(animValue * 4 * math.pi) * 3 : 3.0;
      final handPaint = Paint()
        ..color = justCompleted ? sparkColor : bodyColor
        ..strokeWidth = 2.5
        ..strokeCap = StrokeCap.round;
      canvas.drawLine(
        Offset(cx - 12, cy + 3),
        Offset(cx - 19, cy - 2 - wave),
        handPaint,
      );
      canvas.drawLine(
        Offset(cx + 12, cy + 3),
        Offset(cx + 19, cy - 2 + wave),
        handPaint,
      );
    }

    // Rounded buddy body
    final bodyRect = RRect.fromLTRBAndCorners(
      cx - 13.5,
      cy - 12,
      cx + 13.5,
      cy + 12,
      topLeft: const Radius.circular(13.5),
      topRight: const Radius.circular(13.5),
      bottomLeft: const Radius.circular(9),
      bottomRight: const Radius.circular(9),
    );
    canvas.drawRRect(
      bodyRect,
      Paint()..color = justCompleted ? sparkColor : bodyColor,
    );

    // Visor
    final visorRect = RRect.fromRectAndRadius(
      Rect.fromCenter(
        center: Offset(cx, cy),
        width: 19,
        height: 10,
      ),
      const Radius.circular(5),
    );
    canvas.drawRRect(visorRect, Paint()..color = visorColor);

    if (justCompleted) {
      // Crisp checkmark inside visor
      final checkPaint = Paint()
        ..color = sparkColor
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.0
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round;
      final check = Path()
        ..moveTo(cx - 4.2, cy + 0.2)
        ..lineTo(cx - 1.2, cy + 3.0)
        ..lineTo(cx + 4.5, cy - 2.6);
      canvas.drawPath(check, checkPaint);
    } else if (isArmed || isRefreshing) {
      // Joyful ^ ^ eyes
      final arcPaint = Paint()
        ..color = sparkColor
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.9
        ..strokeCap = StrokeCap.round;
      canvas.drawArc(
        Rect.fromCenter(center: Offset(cx - 4.2, cy + 1), width: 4.5, height: 4),
        math.pi,
        math.pi,
        false,
        arcPaint,
      );
      canvas.drawArc(
        Rect.fromCenter(center: Offset(cx + 4.2, cy + 1), width: 4.5, height: 4),
        math.pi,
        math.pi,
        false,
        arcPaint,
      );
    } else {
      // Curious tracking eyes peeking down while pulling
      final dy = (1 - progress) * 1.4;
      final eyePaint = Paint()..color = eyeColor;
      canvas.drawCircle(Offset(cx - 4.2, cy + dy), 1.75, eyePaint);
      canvas.drawCircle(Offset(cx + 4.2, cy + dy), 1.75, eyePaint);
    }
  }

  @override
  bool shouldRepaint(covariant _SnapchatBuddyPainter oldDelegate) {
    return oldDelegate.progress != progress ||
        oldDelegate.isArmed != isArmed ||
        oldDelegate.isRefreshing != isRefreshing ||
        oldDelegate.justCompleted != justCompleted ||
        oldDelegate.animValue != animValue ||
        oldDelegate.bodyColor != bodyColor ||
        oldDelegate.visorColor != visorColor;
  }
}
