import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

class ChatDateSeparator extends StatelessWidget {
  final String dateLabel;

  const ChatDateSeparator({super.key, required this.dateLabel});

  static String? labelForIndex(
    List<Map<String, dynamic>> messages,
    int realIndex,
  ) {
    final current = messages[realIndex];
    final currentDate = MessageParser.formatDate(
      current['timestamp'] ?? current['created_at'],
    );
    if (currentDate.isEmpty) return null;

    if (realIndex == 0) return currentDate;
    final prev = messages[realIndex - 1];
    final prevDate = MessageParser.formatDate(
      prev['timestamp'] ?? prev['created_at'],
    );
    return currentDate != prevDate ? currentDate : null;
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 10),
      child: Center(
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 3),
          decoration: BoxDecoration(
            color: c.isDark
                ? kSurface.withValues(alpha: 0.72)
                : Colors.black.withValues(alpha: 0.06),
            borderRadius: BorderRadius.circular(10),
          ),
          child: Text(
            dateLabel,
            style: GoogleFonts.spaceGrotesk(
              fontSize: 11,
              color: c.textSecondary,
              fontWeight: FontWeight.w500,
            ),
          ),
        ),
      ),
    );
  }
}
