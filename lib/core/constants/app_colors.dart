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

// Light Mode — Royal Beige & Espresso Luxury Palette
const Color kLightBackground = Color(0xFFEEE5D5); // Champagne Parchment
const Color kLightAppBar = Color(0xFF6A5342); // Light Espresso Mocha
const Color kLightSurface = Color(0xFFFAF6F0); // Warm Alabaster Ivory
const Color kLightInputBg = Color(0xFFE7DCCC); // Silk Sand Field
const Color kLightBorder = Color(0xFFD0C1AB); // Brushed Linen Hairline
const Color kLightDivider = Color(0xFFDACCB8); // Soft Warm Divider
const Color kLightTextPrimary = Color(0xFF231A13); // Obsidian Espresso Ink
const Color kLightTextSecondary = Color(0xFF6B5847); // Toasted Taupe
const Color kRoyalGold = Color(0xFFB5935A); // Muted Champagne Gold

class AppThemeColors {
  final bool isDark;

  const AppThemeColors(this.isDark);

  factory AppThemeColors.of(BuildContext context) {
    return AppThemeColors(Theme.of(context).brightness == Brightness.dark);
  }

  Color get appBar => isDark ? kSentMessage : kLightAppBar;
  Color get background => isDark ? kBackground : kLightBackground;
  Color get surface => isDark ? kSurface : kLightSurface;
  Color get inputBg => isDark ? kInputBackground : kLightInputBg;
  Color get border => isDark ? kInputBorder : kLightBorder;
  Color get divider => isDark ? kDivider : kLightDivider;
  Color get textPrimary => isDark ? kTextPrimary : kLightTextPrimary;
  Color get textSecondary => isDark ? kTextSecondary : kLightTextSecondary;
  Color get cardColor => isDark ? kChatCardColor : kLightSurface;
  Color get searchFill => isDark ? kDivider : kLightInputBg;
  Color get buttonBg => isDark ? kPrimaryVariant : kLightAppBar;
  Color get buttonFg => isDark ? Colors.white : const Color(0xFFFAF6F0);
}

PreferredSizeWidget appBarDivider(BuildContext context) {
  return PreferredSize(
    preferredSize: const Size.fromHeight(0.8),
    child: Container(height: 0.8, color: AppThemeColors.of(context).divider),
  );
}
