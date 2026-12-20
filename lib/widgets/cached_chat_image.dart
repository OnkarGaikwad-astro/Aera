import 'package:aera/core/services/chat_image_cache_service.dart';
import 'package:cached_network_image/cached_network_image.dart';
import 'package:flutter/material.dart';

class CachedChatImage extends StatelessWidget {
  final String imageUrl;
  final double? width;
  final double? height;
  final BoxFit fit;
  final int? memCacheWidth;
  final FilterQuality filterQuality;
  final PlaceholderWidgetBuilder? placeholder;
  final LoadingErrorWidgetBuilder? errorWidget;

  const CachedChatImage({
    super.key,
    required this.imageUrl,
    this.width,
    this.height,
    this.fit = BoxFit.cover,
    this.memCacheWidth,
    this.filterQuality = FilterQuality.low,
    this.placeholder,
    this.errorWidget,
  });

  @override
  Widget build(BuildContext context) {
    final cachedBytes = ChatImageCacheService.instance.getCachedBytes(imageUrl);
    if (cachedBytes != null) {
      return Image.memory(
        cachedBytes,
        width: width,
        height: height,
        fit: fit,
        cacheWidth: memCacheWidth,
        filterQuality: filterQuality,
        gaplessPlayback: true,
        errorBuilder: errorWidget != null
            ? (ctx, err, _) => errorWidget!(ctx, imageUrl, err)
            : (_, _, _) => const Icon(Icons.broken_image),
      );
    }

    ChatImageCacheService.instance.cacheUrl(imageUrl);

    return CachedNetworkImage(
      imageUrl: imageUrl,
      width: width,
      height: height,
      fit: fit,
      memCacheWidth: memCacheWidth,
      filterQuality: filterQuality,
      fadeInDuration: Duration.zero,
      fadeOutDuration: Duration.zero,
      placeholder: placeholder,
      errorWidget: errorWidget ?? (_, _, _) => const Icon(Icons.broken_image),
    );
  }
}
