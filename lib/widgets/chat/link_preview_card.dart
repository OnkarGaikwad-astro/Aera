import 'package:aera/core/services/link_preview_service.dart';
import 'package:cached_network_image/cached_network_image.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

class LinkPreviewCard extends StatefulWidget {
  final String url;

  const LinkPreviewCard({super.key, required this.url});

  @override
  State<LinkPreviewCard> createState() => _LinkPreviewCardState();
}

class _LinkPreviewCardState extends State<LinkPreviewCard> {
  LinkPreviewData? _data;

  @override
  void initState() {
    super.initState();
    _load();
  }

  @override
  void didUpdateWidget(covariant LinkPreviewCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.url != widget.url) {
      _data = null;
      _load();
    }
  }

  Future<void> _load() async {
    final cached = LinkPreviewService.instance.getCached(widget.url);
    if (cached != null) {
      if (mounted) setState(() => _data = cached);
      return;
    }
    final fetched = await LinkPreviewService.instance.fetchPreview(widget.url);
    if (mounted && fetched != null) {
      setState(() => _data = fetched);
    }
  }

  @override
  Widget build(BuildContext context) {
    final host = LinkPreviewService.hostLabel(widget.url);
    final data = _data;
    final title = (data?.title.isNotEmpty ?? false)
        ? data!.title
        : (host.isNotEmpty ? host : widget.url);
    final desc = data?.description ?? '';
    final imageUrl = data?.imageUrl ?? '';
    final site = (data?.siteName.isNotEmpty ?? false) ? data!.siteName : host;

    return Padding(
      padding: const EdgeInsets.only(top: 5, bottom: 2),
      child: Material(
        color: Colors.black.withValues(alpha: 0.075),
        borderRadius: BorderRadius.circular(10),
        clipBehavior: Clip.antiAlias,
        child: InkWell(
          onTap: () {
            HapticFeedback.selectionClick();
            LinkPreviewService.instance.openUrl(widget.url);
          },
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              if (imageUrl.isNotEmpty)
                CachedNetworkImage(
                  imageUrl: imageUrl,
                  width: double.infinity,
                  height: 118,
                  fit: BoxFit.cover,
                  errorWidget: (_, _, _) => const SizedBox.shrink(),
                ),
              Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 9,
                  vertical: 7,
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Row(
                      children: [
                        Icon(
                          Icons.public_rounded,
                          size: 12,
                          color: Colors.black.withValues(alpha: 0.6),
                        ),
                        const SizedBox(width: 4),
                        Expanded(
                          child: Text(
                            site,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: GoogleFonts.exo2(
                              fontSize: 10.5,
                              fontWeight: FontWeight.w600,
                              color: Colors.black.withValues(alpha: 0.62),
                            ),
                          ),
                        ),
                        Icon(
                          Icons.open_in_new_rounded,
                          size: 12,
                          color: Colors.black.withValues(alpha: 0.55),
                        ),
                      ],
                    ),
                    const SizedBox(height: 2),
                    Text(
                      title,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.josefinSans(
                        fontSize: 13,
                        fontWeight: FontWeight.w700,
                        color: Colors.black.withValues(alpha: 0.88),
                        height: 1.2,
                      ),
                    ),
                    if (desc.isNotEmpty) ...[
                      const SizedBox(height: 2),
                      Text(
                        desc,
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        style: GoogleFonts.josefinSans(
                          fontSize: 11.5,
                          color: Colors.black.withValues(alpha: 0.66),
                          height: 1.2,
                        ),
                      ),
                    ],
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
