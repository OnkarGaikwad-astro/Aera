import 'package:aera/core/constants/app_colors.dart';
import 'package:flutter/material.dart';
import 'package:lottie/lottie.dart';

class TypingIndicator extends StatelessWidget {
  final bool isTyping;

  const TypingIndicator({super.key, required this.isTyping});

  @override
  Widget build(BuildContext context) {
    return AnimatedSwitcher(
      duration: const Duration(milliseconds: 200),
      switchInCurve: Curves.easeOutCubic,
      switchOutCurve: Curves.easeInCubic,
      transitionBuilder: (child, anim) => FadeTransition(
        opacity: anim,
        child: SizeTransition(
          sizeFactor: anim,
          axisAlignment: -1,
          child: child,
        ),
      ),
      child: isTyping
          ? Padding(
              key: const ValueKey('typing_on'),
              padding: const EdgeInsets.only(left: 12, right: 12, bottom: 10),
              child: Align(
                alignment: Alignment.topLeft,
                child: Container(
                  height: 30,
                  width: 50,
                  decoration: const BoxDecoration(
                    color: kTextHint,
                    borderRadius: BorderRadius.only(
                      bottomLeft: Radius.circular(15),
                      topLeft: Radius.zero,
                      bottomRight: Radius.circular(15),
                      topRight: Radius.circular(15),
                    ),
                  ),
                  child: Lottie.asset('assets/lotties/Dots.json'),
                ),
              ),
            )
          : const SizedBox.shrink(key: ValueKey('typing_off')),
    );
  }
}
