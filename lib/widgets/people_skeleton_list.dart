import 'package:aera/core/constants/app_colors.dart';
import 'package:flutter/material.dart';

class PeopleSkeletonList extends StatefulWidget {
  final int itemCount;
  final bool circularTrailing;

  const PeopleSkeletonList({
    super.key,
    this.itemCount = 6,
    this.circularTrailing = false,
  });

  @override
  State<PeopleSkeletonList> createState() => _PeopleSkeletonListState();
}

class _PeopleSkeletonListState extends State<PeopleSkeletonList>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller;

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 950),
    )..repeat(reverse: true);
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return AnimatedBuilder(
      animation: _controller,
      builder: (_, __) {
        final baseColor = Color.lerp(
          c.inputBg,
          c.border.withValues(alpha: 0.55),
          _controller.value,
        )!;
        return Material(
          color: c.surface,
          borderRadius: BorderRadius.circular(16),
          clipBehavior: Clip.antiAlias,
          child: ListView.separated(
            shrinkWrap: true,
            physics: const NeverScrollableScrollPhysics(),
            itemCount: widget.itemCount,
            separatorBuilder: (_, __) => Divider(
              height: 1,
              thickness: 0.7,
              indent: 72,
              color: c.divider,
            ),
            itemBuilder: (_, index) {
              final nameWidth = 105.0 + (index % 3) * 28.0;
              return Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 14,
                  vertical: 11,
                ),
                child: Row(
                  children: [
                    Container(
                      width: 46,
                      height: 46,
                      decoration: BoxDecoration(
                        color: baseColor,
                        borderRadius: BorderRadius.circular(14),
                      ),
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Container(
                            width: nameWidth,
                            height: 13,
                            decoration: BoxDecoration(
                              color: baseColor,
                              borderRadius: BorderRadius.circular(6),
                            ),
                          ),
                          const SizedBox(height: 7),
                          Container(
                            width: 150,
                            height: 10,
                            decoration: BoxDecoration(
                              color: baseColor,
                              borderRadius: BorderRadius.circular(5),
                            ),
                          ),
                        ],
                      ),
                    ),
                    const SizedBox(width: 10),
                    Container(
                      width: widget.circularTrailing ? 24 : 50,
                      height: widget.circularTrailing ? 24 : 26,
                      decoration: BoxDecoration(
                        color: baseColor,
                        shape: widget.circularTrailing
                            ? BoxShape.circle
                            : BoxShape.rectangle,
                        borderRadius: widget.circularTrailing
                            ? null
                            : BorderRadius.circular(18),
                      ),
                    ),
                  ],
                ),
              );
            },
          ),
        );
      },
    );
  }
}
