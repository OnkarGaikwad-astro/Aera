import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/avatar_cache_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/widgets/cached_chat_image.dart';
import 'package:cached_network_image/cached_network_image.dart';
import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

class UserAvatar extends StatelessWidget {
  final String imageUrl;
  final double size;
  final double borderRadius;

  const UserAvatar({
    super.key,
    required this.imageUrl,
    this.size = 44,
    this.borderRadius = 10,
  });

  @override
  Widget build(BuildContext context) {
    final resolvedUrl =
        imageUrl.isNotEmpty ? imageUrl : AppConstants.defaultAvatarUrl;
    final cachedBytes = AvatarCacheService.instance.getCachedBytes(resolvedUrl);
    if (cachedBytes == null) {
      AvatarCacheService.instance.cacheUrl(resolvedUrl);
    }

    final dpr = MediaQuery.devicePixelRatioOf(context);
    final decodePx = (size * dpr).round().clamp(64, 320);

    return SizedBox(
      height: size,
      width: size,
      child: ClipRRect(
        borderRadius: BorderRadius.circular(borderRadius),
        child: cachedBytes != null
            ? Image.memory(
                cachedBytes,
                fit: BoxFit.cover,
                gaplessPlayback: true,
                cacheWidth: decodePx,
              )
            : CachedNetworkImage(
                imageUrl: resolvedUrl,
                fit: BoxFit.cover,
                memCacheWidth: decodePx,
                fadeInDuration: Duration.zero,
                fadeOutDuration: Duration.zero,
                placeholder: (_, _) => const Center(
                  child: SizedBox(
                    height: 20,
                    width: 20,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  ),
                ),
                errorWidget: (_, _, _) => const Icon(Icons.person_rounded),
              ),
      ),
    );
  }
}

void showProfileImageDialog(
  BuildContext context, {
  required String imageUrl,
  required String name,
  String? subtitle,
  String? bio,
  String? heroTag,
}) {
  showGeneralDialog<void>(
    context: context,
    barrierDismissible: true,
    barrierLabel: 'Profile photo',
    barrierColor: Colors.black54,
    transitionDuration: const Duration(milliseconds: 180),
    pageBuilder: (dialogContext, _, _) {
      const double imageSize = 290;
      final double dpr = MediaQuery.of(dialogContext).devicePixelRatio;
      final hqUrl = MessageParser.highQualityAvatarUrl(imageUrl);

      final imageWidget = ClipRRect(
        borderRadius: BorderRadius.circular(20),
        child: InteractiveViewer(
          minScale: 1,
          maxScale: 4,
          child: ConstrainedBox(
            constraints: const BoxConstraints(
              maxWidth: imageSize,
              maxHeight: imageSize,
            ),
            child: RepaintBoundary(
              child: CachedNetworkImage(
                imageUrl: hqUrl,
                fit: BoxFit.contain,
                filterQuality: FilterQuality.high,
                memCacheWidth: (imageSize * dpr).round(),
                fadeInDuration: Duration.zero,
                fadeOutDuration: Duration.zero,
                placeholder: (_, _) => const SizedBox(
                  height: 220,
                  width: 220,
                  child: Center(
                    child: CircularProgressIndicator(strokeWidth: 2),
                  ),
                ),
                errorWidget: (_, _, _) => const SizedBox(
                  height: 220,
                  width: 220,
                  child: Icon(
                    Icons.broken_image,
                    size: 42,
                    color: kTextSecondary,
                  ),
                ),
              ),
            ),
          ),
        ),
      );

      final c = AppThemeColors.of(dialogContext);
      return Center(
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 24),
          child: Material(
            color: Colors.transparent,
            child: Container(
              width: 320,
              decoration: BoxDecoration(
                color: c.surface,
                borderRadius: BorderRadius.circular(24),
                border: Border.all(color: c.border, width: 1.2),
                boxShadow: const [
                  BoxShadow(
                    color: Colors.black54,
                    blurRadius: 24,
                    offset: Offset(0, 12),
                  ),
                ],
              ),
              padding: const EdgeInsets.all(14),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Stack(
                    children: [
                      if (heroTag != null)
                        Hero(tag: heroTag, child: imageWidget)
                      else
                        imageWidget,
                      Positioned(
                        right: 8,
                        top: 8,
                        child: GestureDetector(
                          onTap: () => Navigator.pop(dialogContext),
                          child: Container(
                            padding: const EdgeInsets.all(6),
                            decoration: BoxDecoration(
                              color: Colors.black54,
                              borderRadius: BorderRadius.circular(14),
                            ),
                            child: const Icon(
                              Icons.close_rounded,
                              size: 18,
                              color: Colors.white,
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 12),
                  Text(
                    name,
                    textAlign: TextAlign.center,
                    style: GoogleFonts.josefinSans(
                      fontSize: 18,
                      fontWeight: FontWeight.w600,
                      color: c.textPrimary,
                    ),
                  ),
                  if (subtitle != null && subtitle.isNotEmpty) ...[
                    const SizedBox(height: 3),
                    Text(
                      subtitle,
                      textAlign: TextAlign.center,
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 11,
                        color: c.textSecondary,
                      ),
                    ),
                  ],
                  if (bio != null && bio.isNotEmpty) ...[
                    const SizedBox(height: 10),
                    Container(
                      width: double.infinity,
                      padding: const EdgeInsets.all(10),
                      decoration: BoxDecoration(
                        borderRadius: BorderRadius.circular(14),
                        color: c.inputBg,
                        border: Border.all(color: c.border),
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            'BIO',
                            style: GoogleFonts.spaceGrotesk(
                              fontWeight: FontWeight.w600,
                              fontSize: 10,
                              letterSpacing: 1.2,
                              color: c.textSecondary,
                            ),
                          ),
                          const SizedBox(height: 4),
                          Text(
                            bio,
                            style: GoogleFonts.josefinSans(
                              fontSize: 13,
                              color: c.textPrimary,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ],
                ],
              ),
            ),
          ),
        ),
      );
    },
    transitionBuilder: (_, anim, _, child) {
      return FadeTransition(
        opacity: anim,
        child: ScaleTransition(
          scale: Tween<double>(begin: 0.92, end: 1.0).animate(
            CurvedAnimation(parent: anim, curve: Curves.easeOutCubic),
          ),
          child: child,
        ),
      );
    },
  );
}

void showFullScreenImageDialog(BuildContext context, String imageUrl) {
  showDialog<void>(
    context: context,
    barrierColor: Colors.black87,
    builder: (dialogContext) => Dialog(
      backgroundColor: Colors.transparent,
      insetPadding: const EdgeInsets.all(16),
      child: Stack(
        alignment: Alignment.topRight,
        children: [
          ClipRRect(
            borderRadius: BorderRadius.circular(20),
            child: InteractiveViewer(
              minScale: 1,
              maxScale: 5,
              child: CachedChatImage(
                imageUrl: imageUrl,
                filterQuality: FilterQuality.high,
                fit: BoxFit.contain,
                placeholder: (_, _) => const SizedBox(
                  height: 220,
                  child: Center(
                    child: CircularProgressIndicator(strokeWidth: 2),
                  ),
                ),
                errorWidget: (_, _, _) => const Icon(
                  Icons.broken_image,
                  size: 48,
                  color: kTextSecondary,
                ),
              ),
            ),
          ),
          Padding(
            padding: const EdgeInsets.all(8.0),
            child: GestureDetector(
              onTap: () => Navigator.pop(dialogContext),
              child: Container(
                padding: const EdgeInsets.all(6),
                decoration: BoxDecoration(
                  color: Colors.black54,
                  borderRadius: BorderRadius.circular(14),
                ),
                child: const Icon(
                  Icons.close_rounded,
                  size: 20,
                  color: Colors.white,
                ),
              ),
            ),
          ),
        ],
      ),
    ),
  );
}
