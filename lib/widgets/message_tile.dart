import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

class MessageTile extends StatefulWidget {
  final Map<String, dynamic> message;
  final int realIndex;
  final Widget child;
  final VoidCallback onReply;
  final bool enabled;

  const MessageTile({
    super.key,
    required this.message,
    required this.realIndex,
    required this.child,
    required this.onReply,
    this.enabled = true,
  });

  @override
  State<MessageTile> createState() => _MessageTileState();
}

class _MessageTileState extends State<MessageTile>
    with SingleTickerProviderStateMixin {
  static const double _maxDragExtent = 68.0;
  static const double _triggerThreshold = 44.0;

  late final AnimationController _snapController;
  late Animation<double> _snapAnimation;

  double _dragExtent = 0.0;
  bool _triggered = false;

  @override
  void initState() {
    super.initState();
    _snapController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 180),
    );
    _snapAnimation = AlwaysStoppedAnimation<double>(0.0);
    _snapController.addListener(() {
      setState(() {
        _dragExtent = _snapAnimation.value;
      });
    });
  }

  @override
  void dispose() {
    _snapController.dispose();
    super.dispose();
  }

  void _onHorizontalDragUpdate(DragUpdateDetails details) {
    if (_snapController.isAnimating) {
      _snapController.stop();
    }
    final next = (_dragExtent + details.delta.dx).clamp(0.0, _maxDragExtent);
    if (next == _dragExtent) return;

    setState(() {
      _dragExtent = next;
    });

    if (!_triggered && _dragExtent >= _triggerThreshold) {
      _triggered = true;
      HapticFeedback.heavyImpact();
    } else if (_triggered && _dragExtent < _triggerThreshold) {
      _triggered = false;
      HapticFeedback.selectionClick();
    }
  }

  void _onHorizontalDragEnd() {
    if (_triggered && _dragExtent >= _triggerThreshold) {
      widget.onReply();
    }
    _triggered = false;

    _snapAnimation = Tween<double>(begin: _dragExtent, end: 0.0).animate(
      CurvedAnimation(parent: _snapController, curve: Curves.easeOutCubic),
    );
    _snapController.forward(from: 0.0);
  }

  @override
  Widget build(BuildContext context) {
    final progress = (_dragExtent / _triggerThreshold).clamp(0.0, 1.0);

    return GestureDetector(
      behavior: HitTestBehavior.translucent,
      onHorizontalDragUpdate:
          widget.enabled && AppState.instance.swipeToReplyEnabled.value
              ? _onHorizontalDragUpdate
              : null,
      onHorizontalDragEnd:
          widget.enabled && AppState.instance.swipeToReplyEnabled.value
              ? (_) => _onHorizontalDragEnd()
              : null,
      onHorizontalDragCancel:
          widget.enabled && AppState.instance.swipeToReplyEnabled.value
              ? _onHorizontalDragEnd
              : null,
      child: Stack(
        alignment: Alignment.centerLeft,
        children: [
          if (_dragExtent > 2.0)
            Padding(
              padding: const EdgeInsets.only(left: 14),
              child: Opacity(
                opacity: progress,
                child: Transform.scale(
                  scale: 0.6 + (0.4 * progress),
                  child: Builder(
                    builder: (context) {
                      final isDark =
                          Theme.of(context).brightness == Brightness.dark;
                      return Container(
                        padding: const EdgeInsets.all(7),
                        decoration: BoxDecoration(
                          color: isDark
                              ? Colors.white.withValues(alpha: 0.12)
                              : Colors.black.withValues(alpha: 0.08),
                          shape: BoxShape.circle,
                        ),
                        child: Icon(
                          Icons.reply_rounded,
                          color: isDark
                              ? kTextPrimary
                              : const Color(0xFF101C36),
                          size: 18,
                        ),
                      );
                    },
                  ),
                ),
              ),
            ),
          Transform.translate(
            offset: Offset(_dragExtent, 0),
            child: widget.child,
          ),
        ],
      ),
    );
  }
}
