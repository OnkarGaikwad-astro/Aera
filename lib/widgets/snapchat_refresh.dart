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
    with TickerProviderStateMixin {
  static const double _triggerExtent = 104.0;
  static const double _maxExtent = 148.0;

  late final AnimationController _animController;
  late final AnimationController _flyController;
  Timer? _holdHapticTimer;
  int _holdStep = 0;
  double _pullExtent = 0.0;
  bool _armed = false;
  bool _isRefreshing = false;
  bool _isFlying = false;
  bool _justCompleted = false;

  @override
  void initState() {
    super.initState();
    _animController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1150),
    );
    _flyController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 950),
    )..addStatusListener((status) {
        if (status == AnimationStatus.completed && mounted) {
          setState(() => _isFlying = false);
          _flyController.reset();
        }
      });
  }

  @override
  void dispose() {
    _stopHoldHaptics();
    _animController.dispose();
    _flyController.dispose();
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

    // Launch the paper plane across the Home page over the contact tiles!
    _flyController.forward(from: 0.0);
    setState(() {
      _isRefreshing = true;
      _isFlying = true;
      _justCompleted = false;
      _pullExtent = _triggerExtent;
    });
    _animController.repeat();

    try {
      await widget.onRefresh();
    } finally {
      if (mounted) {
        _animController.stop();
        if (AppState.instance.hapticsEnabled.value) {
          HapticFeedback.lightImpact();
        }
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

  double _applyResistance(double raw) {
    if (raw <= _triggerExtent) return raw.clamp(0.0, _triggerExtent);
    final extra = raw - _triggerExtent;
    return (_triggerExtent + extra * 0.40).clamp(0.0, _maxExtent);
  }

  bool _onScrollNotification(ScrollNotification notification) {
    if (_isRefreshing || _justCompleted) return false;

    if (notification is ScrollUpdateNotification) {
      final isDragging = notification.dragDetails != null;
      final pixels = notification.metrics.pixels;

      // User just lifted their finger while armed — fire immediately before
      // BouncingScrollPhysics springs back and clears _armed!
      if (!isDragging && _armed) {
        _stopHoldHaptics();
        _triggerRefresh();
        return false;
      }

      if (pixels < 0) {
        if (!isDragging) return false;
        final next = _applyResistance(-pixels);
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
      final isDragging = notification.dragDetails != null;
      if (!isDragging && _armed) {
        _stopHoldHaptics();
        _triggerRefresh();
        return false;
      }
      if (notification.overscroll < 0 && isDragging) {
        final next =
            _applyResistance(_pullExtent - notification.overscroll * 0.62);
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
    final headerHeight = (_isRefreshing || _justCompleted)
        ? (_isFlying ? 42.0 : _triggerExtent)
        : _pullExtent;

    final bodyColor = _justCompleted
        ? const Color(0xFF34D399)
        : (c.isDark ? const Color(0xFFEEF3FA) : Colors.white);
    final finColor = _justCompleted
        ? const Color(0xFF16A34A)
        : (_armed || _isRefreshing ? kAccent : kPendingBubbleColor);
    final outlineColor = _justCompleted
        ? const Color(0xFF0C3B28)
        : const Color(0xFF0C1830);

    final label = _justCompleted
        ? 'Updated'
        : (_isRefreshing
            ? 'Syncing…'
            : (_armed ? 'Release!' : 'Pull to refresh'));

    return NotificationListener<ScrollNotification>(
      onNotification: _onScrollNotification,
      child: Stack(
        clipBehavior: Clip.none,
        children: [
          Column(
            children: [
              AnimatedContainer(
                duration: Duration(
                  milliseconds: _isRefreshing ||
                          _justCompleted ||
                          _pullExtent == 0
                      ? 220
                      : 0,
                ),
                curve: Curves.easeOutCubic,
                height: headerHeight,
                width: double.infinity,
                clipBehavior: Clip.hardEdge,
                decoration: BoxDecoration(
                  gradient: headerHeight > 8
                      ? LinearGradient(
                          begin: Alignment.topCenter,
                          end: Alignment.bottomCenter,
                          colors: [
                            finColor.withValues(alpha: 0.18 * progress),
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
                                          (_holdStep / 10.0).clamp(0.0, 1.0) *
                                              0.45)
                                      .clamp(0.0, 1.0)
                                  : 0.0;

                              final shakeX = holdIntensity > 0
                                  ? math.sin(t * 26 * math.pi) *
                                      (0.9 + holdIntensity * 2.5)
                                  : 0.0;
                              final shakeY = holdIntensity > 0
                                  ? math.cos(t * 20 * math.pi) *
                                      (0.5 + holdIntensity * 1.4)
                                  : 0.0;
                              final shakeAngle = holdIntensity > 0
                                  ? math.sin(t * 22 * math.pi) *
                                      (0.025 + holdIntensity * 0.06)
                                  : 0.0;

                              final offsetX = _isRefreshing
                                  ? math.sin(t * 2 * math.pi) * 3.5
                                  : shakeX;
                              final offsetY = _isRefreshing
                                  ? math.sin(t * 4 * math.pi) * 3.2
                                  : (_justCompleted
                                      ? -2.0
                                      : (1 - progress) * 14.0 + shakeY);
                              final angle = _isRefreshing
                                  ? math.cos(t * 2 * math.pi) * 0.07
                                  : shakeAngle;
                              final scale = _isRefreshing || _justCompleted
                                  ? 1.0
                                  : (0.76 + progress * 0.24);

                              return Column(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  if (!_isFlying)
                                    Transform.translate(
                                      offset: Offset(offsetX, offsetY),
                                      child: Transform.rotate(
                                        angle: angle,
                                        child: Transform.scale(
                                          scale: scale,
                                          child: CustomPaint(
                                            size: const Size(92, 68),
                                            painter: _PaperPlanePainter(
                                              topColor: bodyColor,
                                              foldColor: finColor,
                                              outlineColor: outlineColor,
                                              progress: progress,
                                              isArmed: _armed,
                                              isRefreshing: _isRefreshing,
                                              justCompleted: _justCompleted,
                                              animValue: t,
                                            ),
                                          ),
                                        ),
                                      ),
                                    ),
                                  const SizedBox(height: 2),
                                  AnimatedSwitcher(
                                    duration:
                                        const Duration(milliseconds: 140),
                                    child: Text(
                                      label,
                                      key: ValueKey(label),
                                      style: GoogleFonts.exo2(
                                        fontSize: 11,
                                        fontWeight: FontWeight.w600,
                                        letterSpacing: 0.35,
                                        color: _justCompleted
                                            ? const Color(0xFF34D399)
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
          // Flyover overlay — plane zooms directly over the contact tiles!
          if (_isFlying)
            Positioned.fill(
              child: IgnorePointer(
                child: AnimatedBuilder(
                  animation: _flyController,
                  builder: (_, _) {
                    final raw = _flyController.value;
                    final t = Curves.easeInOutCubic.transform(raw);
                    return LayoutBuilder(
                      builder: (_, constraints) {
                        final w = constraints.maxWidth;
                        final h = constraints.maxHeight;

                        // Graceful sweeping Bezier path across the contact tiles
                        final p0 = Offset(w * 0.50, 44);
                        final p1 = Offset(w * 0.08, h * 0.42);
                        final p2 = Offset(w * 0.66, h * 0.14);
                        final p3 = Offset(w + 130, h * 0.48);

                        Offset bezier(double u) {
                          final mu = 1 - u;
                          return p0 * (mu * mu * mu) +
                              p1 * (3 * mu * mu * u) +
                              p2 * (3 * mu * u * u) +
                              p3 * (u * u * u);
                        }

                        final pos = bezier(t);
                        final ahead = bezier((t + 0.02).clamp(0.0, 1.0));
                        final dx = ahead.dx - pos.dx;
                        final dy = ahead.dy - pos.dy;
                        final angle = math.atan2(dy, dx) + 0.31;
                        final scale = t < 0.1
                            ? (1.0 - (0.04 * (t / 0.1)))
                            : (1.0 + math.sin(t * math.pi) * 0.38);
                        final opacity =
                            t > 0.80 ? ((1 - t) / 0.20).clamp(0.0, 1.0) : 1.0;

                        return Stack(
                          clipBehavior: Clip.none,
                          children: [
                            // Smooth tapering ribbon contrail + subtle twinkling dots
                            CustomPaint(
                              size: Size(w, h),
                              painter: _FlightTrailPainter(
                                p0: p0,
                                p1: p1,
                                p2: p2,
                                p3: p3,
                                progress: t,
                                opacity: opacity,
                              ),
                            ),
                            // Flying paper plane soaring over the contact list
                            Positioned(
                              left: pos.dx - 46,
                              top: pos.dy - 34,
                              child: Opacity(
                                opacity: opacity,
                                child: Transform.rotate(
                                  angle: angle,
                                  child: Transform.scale(
                                    scale: scale,
                                    child: CustomPaint(
                                      size: const Size(92, 68),
                                      painter: _PaperPlanePainter(
                                        topColor: c.isDark
                                            ? const Color(0xFFEEF3FA)
                                            : Colors.white,
                                        foldColor: kAccent,
                                        outlineColor: const Color(0xFF0C1830),
                                        progress: 1.0,
                                        isArmed: true,
                                        isRefreshing: true,
                                        justCompleted: false,
                                        animValue: raw,
                                      ),
                                    ),
                                  ),
                                ),
                              ),
                            ),
                          ],
                        );
                      },
                    );
                  },
                ),
              ),
            ),
        ],
      ),
    );
  }
}

class _PaperPlanePainter extends CustomPainter {
  final Color topColor;
  final Color foldColor;
  final Color outlineColor;
  final double progress;
  final bool isArmed;
  final bool isRefreshing;
  final bool justCompleted;
  final double animValue;

  const _PaperPlanePainter({
    required this.topColor,
    required this.foldColor,
    required this.outlineColor,
    required this.progress,
    required this.isArmed,
    required this.isRefreshing,
    required this.justCompleted,
    required this.animValue,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final sx = size.width / 110;
    final sy = size.height / 80;

    Offset pt(double x, double y) => Offset(x * sx, y * sy);

    // Animated trail dots while armed or syncing
    if (isRefreshing || isArmed) {
      final pulse = isRefreshing
          ? 0.45 + 0.55 * math.sin(animValue * 4 * math.pi).abs()
          : 0.7;
      canvas.drawCircle(
        pt(20, 54),
        3.0 * sx,
        Paint()..color = kAccentVariant.withValues(alpha: pulse * 0.85),
      );
      canvas.drawCircle(
        pt(30, 58),
        2.3 * sx,
        Paint()..color = kAccent.withValues(alpha: pulse * 0.75),
      );
    }

    // Outer paper plane wing silhouette
    final plane = Path()
      ..moveTo(18 * sx, 39 * sy)
      ..lineTo(90 * sx, 16 * sy)
      ..lineTo(66 * sx, 64 * sy)
      ..lineTo(50 * sx, 47 * sy)
      ..close();

    canvas.drawShadow(plane, Colors.black.withValues(alpha: 0.30), 5, true);
    canvas.drawPath(plane, Paint()..color = topColor);
    canvas.drawPath(
      plane,
      Paint()
        ..color = outlineColor
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.3
        ..strokeJoin = StrokeJoin.round,
    );

    // Shaded center fold
    final fold = Path()
      ..moveTo(90 * sx, 16 * sy)
      ..lineTo(50 * sx, 47 * sy)
      ..lineTo(47 * sx, 61 * sy)
      ..lineTo(58 * sx, 51 * sy)
      ..close();
    canvas.drawPath(fold, Paint()..color = foldColor);
    canvas.drawPath(
      fold,
      Paint()
        ..color = outlineColor
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.1
        ..strokeJoin = StrokeJoin.round,
    );

    if (justCompleted) {
      final check = Path()
        ..moveTo(46 * sx, 42 * sy)
        ..lineTo(52 * sx, 48 * sy)
        ..lineTo(64 * sx, 35 * sy);
      canvas.drawPath(
        check,
        Paint()
          ..color = const Color(0xFF0C3B28)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 3.2
          ..strokeCap = StrokeCap.round
          ..strokeJoin = StrokeJoin.round,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _PaperPlanePainter oldDelegate) {
    return oldDelegate.progress != progress ||
        oldDelegate.isArmed != isArmed ||
        oldDelegate.isRefreshing != isRefreshing ||
        oldDelegate.justCompleted != justCompleted ||
        oldDelegate.animValue != animValue ||
        oldDelegate.topColor != topColor ||
        oldDelegate.foldColor != foldColor ||
        oldDelegate.outlineColor != outlineColor;
  }
}

class _FlightTrailPainter extends CustomPainter {
  final Offset p0;
  final Offset p1;
  final Offset p2;
  final Offset p3;
  final double progress;
  final double opacity;

  const _FlightTrailPainter({
    required this.p0,
    required this.p1,
    required this.p2,
    required this.p3,
    required this.progress,
    required this.opacity,
  });

  Offset _bezier(double u) {
    final mu = 1 - u;
    return p0 * (mu * mu * mu) +
        p1 * (3 * mu * mu * u) +
        p2 * (3 * mu * u * u) +
        p3 * (u * u * u);
  }

  @override
  void paint(Canvas canvas, Size size) {
    if (progress <= 0.02) return;
    final tailStart = (progress - 0.36).clamp(0.0, progress);
    const segments = 24;

    for (int i = 0; i < segments; i++) {
      final t0 = tailStart + (progress - tailStart) * (i / segments);
      final t1 = tailStart + (progress - tailStart) * ((i + 1) / segments);
      final frac = (i + 1) / segments;
      final paint = Paint()
        ..color = (i.isEven ? kAccent : kAccentVariant)
            .withValues(alpha: frac * 0.62 * opacity)
        ..strokeWidth = 1.6 + frac * 3.8
        ..strokeCap = StrokeCap.round
        ..style = PaintingStyle.stroke;
      canvas.drawLine(_bezier(t0), _bezier(t1), paint);
    }

    // Subtle twinkling trail sparks behind the plane
    for (int s = 1; s <= 4; s++) {
      final u = (progress - s * 0.065).clamp(0.0, 1.0);
      if (u <= 0) continue;
      final pt = _bezier(u);
      final offset = Offset(
        pt.dx + (s.isEven ? 10.0 : -11.0),
        pt.dy + (s.isOdd ? 9.0 : -8.0),
      );
      final r = (3.4 - s * 0.5).clamp(1.4, 3.5);
      canvas.drawCircle(
        offset,
        r,
        Paint()
          ..color = kAccentVariant.withValues(alpha: (1 - s / 5.0) * 0.72 * opacity),
      );
    }
  }

  @override
  bool shouldRepaint(covariant _FlightTrailPainter oldDelegate) {
    return oldDelegate.progress != progress || oldDelegate.opacity != opacity;
  }
}
