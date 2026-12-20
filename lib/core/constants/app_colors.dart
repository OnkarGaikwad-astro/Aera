import 'package:flutter/material.dart';

const Color kPrimary = Color(0xFF0F1E44); // Aurex Deep Space
const Color kPrimaryVariant = Color(0xFF1C3C7C); // Orbit Blue

const Color kAccent = Color(0xFF4ABDF1); // Ion Flash
const Color kAccentVariant = Color(0xFF78D7FF); // Star Glow

const Color kBackground = Color(0xFF0A0D1A); // Dark Cosmos
const Color kSurface = Color(0xFF0E1A33); // Deep Surface
const Color kDivider = Color(0xFF1B2A4A); // Cosmic Line

const Color kSentMessage = Color(0xFF10254F);
const Color kReceivedMessage = Color(0xFF0E1A33);
const Color kMessageText = Color(0xFFE6F4FF);

const Color kTextPrimary = Color(0xFFDCE6F5);
const Color kTextSecondary = Color(0xFF8FA7C8);
const Color kTextHint = Color(0xFF5C6A82);

const Color kIcon = Color(0xFF4ABDF1);
const Color kInputBackground = Color(0xFF121A2E);
const Color kInputBorder = Color(0xFF1E2A45);

const Color kChatCardColor = Color.fromARGB(133, 16, 37, 79);
const Color kSentBubbleColor = Color.fromARGB(255, 130, 158, 190);
const Color kReceivedBubbleColor = Color.fromARGB(255, 109, 168, 174);
const Color kAurexBubbleColor = Color(0xFFCDBBA7);
const Color kPendingBubbleColor = Color(0xFF5BB9A8);

class AppThemeColors {
  final bool isDark;

  const AppThemeColors(this.isDark);

  factory AppThemeColors.of(BuildContext context) {
    return AppThemeColors(Theme.of(context).brightness == Brightness.dark);
  }

  Color get appBar => isDark ? kSentMessage : kTextHint;
  Color get surface => isDark ? kSurface : Colors.white;
  Color get inputBg => isDark ? kInputBackground : const Color(0xFFF3F6FB);
  Color get border => isDark ? kInputBorder : const Color(0xFFD5DFEE);
  Color get divider => isDark ? kDivider : const Color(0xFFE1E8F3);
  Color get textPrimary => isDark ? kTextPrimary : const Color(0xFF101C36);
  Color get textSecondary => isDark ? kTextSecondary : const Color(0xFF4C5E7D);
  Color get cardColor =>
      isDark ? kChatCardColor : Colors.white;
  Color get searchFill => isDark ? kDivider : Colors.white;
}

PreferredSizeWidget appBarDivider(BuildContext context) {
  return PreferredSize(
    preferredSize: const Size.fromHeight(0.8),
    child: Container(height: 0.8, color: AppThemeColors.of(context).divider),
  );
}
