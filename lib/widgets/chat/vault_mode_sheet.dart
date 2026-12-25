import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/vault_service.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

Future<void> showVaultModeSheet(
  BuildContext context, {
  required String chatId,
}) {
  final c = AppThemeColors.of(context);
  final existing = VaultService.instance.getPassphrase(chatId) ?? '';
  final controller = TextEditingController(text: existing);
  final isOn = existing.isNotEmpty;

  return showModalBottomSheet<void>(
    context: context,
    isScrollControlled: true,
    backgroundColor: c.surface,
    shape: const RoundedRectangleBorder(
      borderRadius: BorderRadius.vertical(top: Radius.circular(22)),
    ),
    builder: (ctx) => SafeArea(
      child: Padding(
        padding: EdgeInsets.fromLTRB(
          20,
          12,
          20,
          MediaQuery.viewInsetsOf(ctx).bottom + 20,
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Center(
              child: Container(
                width: 38,
                height: 4,
                decoration: BoxDecoration(
                  color: c.border,
                  borderRadius: BorderRadius.circular(2),
                ),
              ),
            ),
            const SizedBox(height: 16),
            Row(
              children: [
                Icon(
                  isOn ? Icons.lock_rounded : Icons.lock_open_rounded,
                  color: isOn ? kAccent : c.textSecondary,
                  size: 20,
                ),
                const SizedBox(width: 8),
                Text(
                  'Vault Mode (E2EE)',
                  style: GoogleFonts.josefinSans(
                    fontSize: 18,
                    fontWeight: FontWeight.w600,
                    color: c.textPrimary,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 6),
            Text(
              'Messages are encrypted locally on your device before being sent to Supabase. Share the exact same passphrase with the other person to read messages.',
              style: GoogleFonts.exo2(
                fontSize: 12.5,
                color: c.textSecondary,
                height: 1.4,
              ),
            ),
            const SizedBox(height: 14),
            TextField(
              controller: controller,
              obscureText: false,
              style: GoogleFonts.exo2(color: c.textPrimary),
              decoration: InputDecoration(
                hintText: 'Shared secret passphrase…',
                hintStyle: GoogleFonts.exo2(color: c.textSecondary),
                prefixIcon: Icon(Icons.key_rounded, color: c.textSecondary),
                filled: true,
                fillColor: c.inputBg,
                enabledBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(14),
                  borderSide: BorderSide(color: c.border),
                ),
                focusedBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(14),
                  borderSide: const BorderSide(color: kAccent, width: 1.3),
                ),
              ),
            ),
            const SizedBox(height: 14),
            Row(
              children: [
                Expanded(
                  child: SizedBox(
                    height: 46,
                    child: ElevatedButton(
                      onPressed: () {
                        final pass = controller.text.trim();
                        if (pass.isEmpty) return;
                        HapticFeedback.selectionClick();
                        VaultService.instance.setPassphrase(chatId, pass);
                        Navigator.pop(ctx);
                      },
                      style: ElevatedButton.styleFrom(
                        backgroundColor: c.isDark ? kPrimaryVariant : kPrimary,
                        foregroundColor: Colors.white,
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(13),
                        ),
                      ),
                      child: Text(
                        isOn ? 'Update Key' : 'Enable Vault',
                        style: GoogleFonts.josefinSans(
                          fontWeight: FontWeight.w600,
                          fontSize: 14.5,
                        ),
                      ),
                    ),
                  ),
                ),
                if (isOn) ...[
                  const SizedBox(width: 10),
                  SizedBox(
                    height: 46,
                    child: OutlinedButton(
                      onPressed: () {
                        HapticFeedback.selectionClick();
                        VaultService.instance.disable(chatId);
                        Navigator.pop(ctx);
                      },
                      style: OutlinedButton.styleFrom(
                        foregroundColor: const Color(0xFFD14343),
                        side: const BorderSide(color: Color(0xFFD14343)),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(13),
                        ),
                      ),
                      child: Text(
                        'Turn Off',
                        style: GoogleFonts.josefinSans(
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                  ),
                ],
              ],
            ),
          ],
        ),
      ),
    ),
  );
}
