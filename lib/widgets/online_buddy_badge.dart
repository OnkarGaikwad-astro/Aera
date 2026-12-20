import 'package:flutter/material.dart';

class OnlineBuddyBadge extends StatefulWidget {
  final Color borderColor;
  final Color visorColor;
  final Color eyeColor;

  const OnlineBuddyBadge({
    super.key,
    required this.borderColor,
    required this.visorColor,
    required this.eyeColor,
  });

  @override
  State<OnlineBuddyBadge> createState() => _OnlineBuddyBadgeState();
}

class _OnlineBuddyBadgeState extends State<OnlineBuddyBadge>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller;

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 2400),
    )..repeat();
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: 24,
      height: 18,
      child: AnimatedBuilder(
        animation: _controller,
        builder: (_, _) {
          final v = _controller.value;
          final pulse = Curves.easeOut.transform(v);
          final isBlinking = v > 0.86 && v < 0.94;
          final bob = (v < 0.5 ? v * 2 : (1 - v) * 2) * -1.2;

          return Stack(
            alignment: Alignment.center,
            clipBehavior: Clip.none,
            children: [
              Transform.scale(
                scale: 0.9 + (pulse * 0.55),
                child: Container(
                  width: 18,
                  height: 13,
                  decoration: BoxDecoration(
                    borderRadius: BorderRadius.circular(10),
                    color: const Color(0xFF4ADE80).withValues(
                      alpha: (1 - pulse) * 0.36,
                    ),
                  ),
                ),
              ),
              Transform.translate(
                offset: Offset(0, bob),
                child: CustomPaint(
                  size: const Size(22, 15),
                  painter: _OnlineBuddyPainter(
                    borderColor: widget.borderColor,
                    visorColor: widget.visorColor,
                    eyeColor: widget.eyeColor,
                    isBlinking: isBlinking,
                  ),
                ),
              ),
            ],
          );
        },
      ),
    );
  }
}

class _OnlineBuddyPainter extends CustomPainter {
  final Color borderColor;
  final Color visorColor;
  final Color eyeColor;
  final bool isBlinking;

  const _OnlineBuddyPainter({
    required this.borderColor,
    required this.visorColor,
    required this.eyeColor,
    required this.isBlinking,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final w = size.width;
    final h = size.height;

    final bodyRect = RRect.fromLTRBAndCorners(
      1,
      2,
      w - 1,
      h - 0.5,
      topLeft: const Radius.circular(10),
      topRight: const Radius.circular(10),
      bottomLeft: const Radius.circular(5),
      bottomRight: const Radius.circular(5),
    );

    final borderPaint = Paint()
      ..color = borderColor
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.6;
    canvas.drawRRect(bodyRect, borderPaint);

    final bodyPaint = Paint()
      ..shader = const LinearGradient(
        begin: Alignment.topLeft,
        end: Alignment.bottomRight,
        colors: [Color(0xFF6EE7B7), Color(0xFF22C55E)],
      ).createShader(Rect.fromLTWH(0, 0, w, h));
    canvas.drawRRect(bodyRect, bodyPaint);

    final visorRect = RRect.fromRectAndRadius(
      Rect.fromCenter(
        center: Offset(w / 2, h * 0.58),
        width: w * 0.58,
        height: h * 0.42,
      ),
      const Radius.circular(4),
    );
    canvas.drawRRect(visorRect, Paint()..color = visorColor);

    final eyePaint = Paint()..color = eyeColor;
    final leftX = w * 0.39;
    final rightX = w * 0.61;
    final eyeY = h * 0.58;

    if (isBlinking) {
      final linePaint = Paint()
        ..color = eyeColor
        ..strokeWidth = 1.3
        ..strokeCap = StrokeCap.round;
      canvas.drawLine(
        Offset(leftX - 1.5, eyeY),
        Offset(leftX + 1.5, eyeY),
        linePaint,
      );
      canvas.drawLine(
        Offset(rightX - 1.5, eyeY),
        Offset(rightX + 1.5, eyeY),
        linePaint,
      );
    } else {
      canvas.drawCircle(Offset(leftX, eyeY), 1.35, eyePaint);
      canvas.drawCircle(Offset(rightX, eyeY), 1.35, eyePaint);
    }
  }

  @override
  bool shouldRepaint(covariant _OnlineBuddyPainter oldDelegate) {
    return oldDelegate.isBlinking != isBlinking ||
        oldDelegate.borderColor != borderColor ||
        oldDelegate.visorColor != visorColor ||
        oldDelegate.eyeColor != eyeColor;
  }
}
