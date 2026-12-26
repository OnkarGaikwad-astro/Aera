import 'package:aera/core/services/app_state.dart';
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
const Color kLightAppBar = Color(0xFF8B725E); // Soft Light Espresso Latte
const Color kLightSurface = Color(0xFFFAF6F0); // Warm Alabaster Ivory
const Color kLightInputBg = Color(0xFFE7DCCC); // Silk Sand Field
const Color kLightBorder = Color(0xFFD0C1AB); // Brushed Linen Hairline
const Color kLightDivider = Color(0xFFDACCB8); // Soft Warm Divider
const Color kLightTextPrimary = Color(0xFF231A13); // Obsidian Espresso Ink
const Color kLightTextSecondary = Color(0xFF6B5847); // Toasted Taupe
const Color kRoyalGold = Color(0xFFB5935A); // Muted Champagne Gold

// AMOLED Mode — True Pitch Black Palette (#000000)
const Color kAmoledBackground = Color(0xFF000000);
const Color kAmoledAppBar = Color(0xFF000000);
const Color kAmoledSurface = Color(0xFF0A0A0A);
const Color kAmoledInputBg = Color(0xFF141414);
const Color kAmoledBorder = Color(0xFF242424);
const Color kAmoledDivider = Color(0xFF1C1C1C);
const Color kAmoledTextPrimary = Color(0xFFF2F2F2);
const Color kAmoledTextSecondary = Color(0xFF8E8E93);
const Color kAmoledButtonBg = Color(0xFF222222);
const Color kAmoledSentBubble = Color(0xFF222222);
const Color kAmoledReceivedBubble = Color(0xFF121212);
const Color kAmoledAurexBubble = Color(0xFF16212B);

class AppThemeColors {
  final bool isDark;
  final bool isAmoled;

  const AppThemeColors(this.isDark, {this.isAmoled = false});

  factory AppThemeColors.of(BuildContext context) {
    final dark = Theme.of(context).brightness == Brightness.dark;
    return AppThemeColors(
      dark,
      isAmoled: dark && AppState.instance.amoledMode.value,
    );
  }

  Color get appBar =>
      isDark ? (isAmoled ? kAmoledAppBar : kSentMessage) : kLightAppBar;
  Color get background =>
      isDark ? (isAmoled ? kAmoledBackground : kBackground) : kLightBackground;
  Color get surface =>
      isDark ? (isAmoled ? kAmoledSurface : kSurface) : kLightSurface;
  Color get inputBg =>
      isDark ? (isAmoled ? kAmoledInputBg : kInputBackground) : kLightInputBg;
  Color get border =>
      isDark ? (isAmoled ? kAmoledBorder : kInputBorder) : kLightBorder;
  Color get divider =>
      isDark ? (isAmoled ? kAmoledDivider : kDivider) : kLightDivider;
  Color get textPrimary => isDark
      ? (isAmoled ? kAmoledTextPrimary : kTextPrimary)
      : kLightTextPrimary;
  Color get textSecondary => isDark
      ? (isAmoled ? kAmoledTextSecondary : kTextSecondary)
      : kLightTextSecondary;
  Color get cardColor =>
      isDark ? (isAmoled ? kAmoledSurface : kChatCardColor) : kLightSurface;
  Color get searchFill =>
      isDark ? (isAmoled ? kAmoledInputBg : kDivider) : kLightInputBg;
  Color get buttonBg =>
      isDark ? (isAmoled ? kAmoledButtonBg : kPrimaryVariant) : kLightAppBar;
  Color get buttonFg => isDark ? Colors.white : const Color(0xFFFAF6F0);
  Color get sentBubble => isDark
      ? (isAmoled ? kAmoledSentBubble : kSentBubbleColor)
      : const Color(0xFFD7C6AF);
  Color get receivedBubble => isDark
      ? (isAmoled ? kAmoledReceivedBubble : kReceivedBubbleColor)
      : const Color(0xFFFAF6F0);
  Color get aurexBubble => isDark
      ? (isAmoled ? kAmoledAurexBubble : kAurexBubbleColor)
      : const Color(0xFFD8E0D5);
  Color get pendingBubble => isDark
      ? (isAmoled ? const Color(0xFF2B2B2B) : kPendingBubbleColor)
      : const Color(0xFFCBB69C);
}

PreferredSizeWidget appBarDivider(BuildContext context) {
  return PreferredSize(
    preferredSize: const Size.fromHeight(0.8),
    child: Container(height: 0.8, color: AppThemeColors.of(context).divider),
  );
}
