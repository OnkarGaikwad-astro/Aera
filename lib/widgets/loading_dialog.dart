import 'package:aera/core/constants/app_colors.dart';
import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

void showLoadingDialog(BuildContext context, String text) {
  showDialog<void>(
    context: context,
    barrierDismissible: false,
    builder: (_) => Dialog(
      backgroundColor: kDivider,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 15, horizontal: 15),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            const SizedBox(
              width: 22,
              height: 22,
              child: CircularProgressIndicator(
                strokeWidth: 2,
                color: kTextPrimary,
              ),
            ),
            const SizedBox(width: 16),
            Flexible(
              child: Text(
                text,
                style: GoogleFonts.josefinSans(fontSize: 15, color: kTextPrimary),
              ),
            ),
          ],
        ),
      ),
    ),
  );
}
