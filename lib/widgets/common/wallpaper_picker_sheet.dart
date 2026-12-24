import 'dart:convert';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/media_service.dart';
import 'package:aera/widgets/common/wallpaper_background.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

Future<void> showWallpaperPickerSheet(
  BuildContext context, {
  required String title,
  required String currentValue,
  required ValueChanged<String> onSelected,
}) {
  final c = AppThemeColors.of(context);
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: c.surface,
    shape: const RoundedRectangleBorder(
      borderRadius: BorderRadius.vertical(top: Radius.circular(22)),
    ),
    builder: (ctx) => _WallpaperPickerSheet(
      title: title,
      currentValue: currentValue,
      onSelected: onSelected,
    ),
  );
}

class _WallpaperPickerSheet extends StatefulWidget {
  final String title;
  final String currentValue;
  final ValueChanged<String> onSelected;

  const _WallpaperPickerSheet({
    required this.title,
    required this.currentValue,
    required this.onSelected,
  });

  @override
  State<_WallpaperPickerSheet> createState() => _WallpaperPickerSheetState();
}

class _WallpaperPickerSheetState extends State<_WallpaperPickerSheet> {
  bool _picking = false;

  Future<void> _pickCustomImage() async {
    if (_picking) return;
    setState(() => _picking = true);
    try {
      final file = await MediaService.instance.pickImageFromGallery(
        imageQuality: 60,
      );
      if (file == null) return;
      final bytes = await file.readAsBytes();
      if (bytes.isEmpty) return;
      final encoded = 'img:${base64Encode(bytes)}';
      if (!mounted) return;
      HapticFeedback.selectionClick();
      widget.onSelected(encoded);
      Navigator.pop(context);
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Could not set image: $e')),
      );
    } finally {
      if (mounted) setState(() => _picking = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final isCustom = widget.currentValue.startsWith('img:');

    return SafeArea(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(18, 12, 18, 18),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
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
            const SizedBox(height: 14),
            Text(
              widget.title,
              style: GoogleFonts.josefinSans(
                fontSize: 18,
                fontWeight: FontWeight.w600,
                color: c.textPrimary,
              ),
            ),
            const SizedBox(height: 4),
            Text(
              'Pick a preset theme or choose any image from your device.',
              style: GoogleFonts.exo2(
                fontSize: 12.5,
                color: c.textSecondary,
              ),
            ),
            const SizedBox(height: 16),
            SizedBox(
              height: 86,
              child: ListView.separated(
                scrollDirection: Axis.horizontal,
                itemCount: WallpaperPresets.all.length + (isCustom ? 1 : 0),
                separatorBuilder: (_, _) => const SizedBox(width: 10),
                itemBuilder: (_, i) {
                  if (isCustom && i == 0) {
                    return Column(
                      children: [
                        Container(
                          width: 62,
                          height: 62,
                          decoration: BoxDecoration(
                            borderRadius: BorderRadius.circular(14),
                            border: Border.all(color: kAccent, width: 2.2),
                            image: DecorationImage(
                              image: MemoryImage(
                                base64Decode(widget.currentValue.substring(4)),
                              ),
                              fit: BoxFit.cover,
                            ),
                          ),
                          child: const Center(
                            child: Icon(
                              Icons.check_rounded,
                              color: Colors.white,
                              size: 20,
                            ),
                          ),
                        ),
                        const SizedBox(height: 5),
                        Text(
                          'Custom',
                          style: GoogleFonts.exo2(
                            fontSize: 11,
                            fontWeight: FontWeight.w600,
                            color: c.textPrimary,
                          ),
                        ),
                      ],
                    );
                  }
                  final preset = WallpaperPresets.all[isCustom ? i - 1 : i];
                  final selected = widget.currentValue == preset.id;
                  return GestureDetector(
                    onTap: () {
                      HapticFeedback.selectionClick();
                      widget.onSelected(preset.id);
                      Navigator.pop(context);
                    },
                    child: Column(
                      children: [
                        Container(
                          width: 62,
                          height: 62,
                          decoration: BoxDecoration(
                            color: preset.id.isEmpty
                                ? (c.isDark ? kBackground : const Color(0xFFEEF2F8))
                                : null,
                            gradient: WallpaperPresets.decorationFor(preset.id)
                                ?.gradient,
                            image: preset.id.startsWith('asset:')
                                ? DecorationImage(
                                    image: AssetImage(preset.id.substring(6)),
                                    fit: BoxFit.cover,
                                  )
                                : null,
                            borderRadius: BorderRadius.circular(14),
                            border: Border.all(
                              color: selected ? kAccent : c.border,
                              width: selected ? 2.2 : 1,
                            ),
                          ),
                          child: selected
                              ? Center(
                                  child: Icon(
                                    Icons.check_rounded,
                                    color: preset.id.isEmpty && !c.isDark
                                        ? kPrimary
                                        : Colors.white,
                                    size: 20,
                                  ),
                                )
                              : null,
                        ),
                        const SizedBox(height: 5),
                        Text(
                          preset.label,
                          style: GoogleFonts.exo2(
                            fontSize: 11,
                            fontWeight:
                                selected ? FontWeight.w600 : FontWeight.w400,
                            color: selected ? c.textPrimary : c.textSecondary,
                          ),
                        ),
                      ],
                    ),
                  );
                },
              ),
            ),
            const SizedBox(height: 16),
            Row(
              children: [
                Expanded(
                  child: SizedBox(
                    height: 46,
                    child: ElevatedButton.icon(
                      onPressed: _picking ? null : _pickCustomImage,
                      style: ElevatedButton.styleFrom(
                        backgroundColor: c.isDark ? kPrimaryVariant : kPrimary,
                        foregroundColor: Colors.white,
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(13),
                        ),
                      ),
                      icon: _picking
                          ? const SizedBox(
                              width: 16,
                              height: 16,
                              child: CircularProgressIndicator(
                                strokeWidth: 2,
                                color: Colors.white,
                              ),
                            )
                          : const Icon(Icons.photo_library_outlined, size: 18),
                      label: Text(
                        isCustom ? 'Change Image' : 'Choose Image',
                        style: GoogleFonts.josefinSans(
                          fontWeight: FontWeight.w600,
                          fontSize: 14,
                        ),
                      ),
                    ),
                  ),
                ),
                if (widget.currentValue.isNotEmpty) ...[
                  const SizedBox(width: 10),
                  SizedBox(
                    height: 46,
                    child: OutlinedButton(
                      onPressed: () {
                        HapticFeedback.selectionClick();
                        widget.onSelected('');
                        Navigator.pop(context);
                      },
                      style: OutlinedButton.styleFrom(
                        foregroundColor: c.textPrimary,
                        side: BorderSide(color: c.border),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(13),
                        ),
                      ),
                      child: Text(
                        'Reset',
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
    );
  }
}
