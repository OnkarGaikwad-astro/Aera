import 'dart:convert';

import 'package:aera/core/constants/app_constants.dart';
import 'package:flutter/foundation.dart';
import 'package:hive_flutter/hive_flutter.dart';
import 'package:http/http.dart' as http;
import 'package:url_launcher/url_launcher.dart';

class LinkPreviewData {
  final String url;
  final String title;
  final String description;
  final String imageUrl;
  final String siteName;

  const LinkPreviewData({
    required this.url,
    required this.title,
    this.description = '',
    this.imageUrl = '',
    this.siteName = '',
  });

  bool get hasRichInfo =>
      title.isNotEmpty || description.isNotEmpty || imageUrl.isNotEmpty;

  Map<String, dynamic> toJson() => {
        'url': url,
        'title': title,
        'description': description,
        'imageUrl': imageUrl,
        'siteName': siteName,
      };

  factory LinkPreviewData.fromJson(Map<String, dynamic> map) => LinkPreviewData(
        url: map['url']?.toString() ?? '',
        title: map['title']?.toString() ?? '',
        description: map['description']?.toString() ?? '',
        imageUrl: map['imageUrl']?.toString() ?? '',
        siteName: map['siteName']?.toString() ?? '',
      );
}

class LinkPreviewService {
  LinkPreviewService._();
  static final LinkPreviewService instance = LinkPreviewService._();

  static final RegExp urlRegex = RegExp(
    r'https?:\/\/[^\s<>\[\](){}"' "'" r']+',
    caseSensitive: false,
  );

  final Map<String, LinkPreviewData> _memory = {};
  final Map<String, Future<LinkPreviewData?>> _inFlight = {};

  static String? extractFirstUrl(String text) {
    final match = urlRegex.firstMatch(text);
    if (match == null) return null;
    var url = match.group(0) ?? '';
    while (url.endsWith('.') ||
        url.endsWith(',') ||
        url.endsWith(')') ||
        url.endsWith('!') ||
        url.endsWith('?')) {
      url = url.substring(0, url.length - 1);
    }
    return url.isEmpty ? null : url;
  }

  static String hostLabel(String rawUrl) {
    final uri = Uri.tryParse(rawUrl);
    final host = uri?.host ?? '';
    return host.startsWith('www.') ? host.substring(4) : host;
  }

  LinkPreviewData? getCached(String url) {
    if (_memory.containsKey(url)) return _memory[url];
    try {
      final box = Hive.box(AppConstants.hiveBoxCache);
      final raw = box.get('link_preview:$url');
      if (raw is String && raw.isNotEmpty) {
        final decoded = jsonDecode(raw);
        if (decoded is Map) {
          final data =
              LinkPreviewData.fromJson(Map<String, dynamic>.from(decoded));
          _memory[url] = data;
          return data;
        }
      }
    } catch (_) {}
    return null;
  }

  Future<LinkPreviewData?> fetchPreview(String url) {
    final cached = getCached(url);
    if (cached != null) return Future.value(cached);
    return _inFlight[url] ??= _fetchInternal(url).whenComplete(() {
      _inFlight.remove(url);
    });
  }

  Future<LinkPreviewData?> _fetchInternal(String url) async {
    final fallbackHost = hostLabel(url);
    final fallback = LinkPreviewData(
      url: url,
      title: fallbackHost.isNotEmpty ? fallbackHost : url,
      siteName: fallbackHost,
    );

    if (kIsWeb) {
      _memory[url] = fallback;
      return fallback;
    }

    try {
      final res = await http.get(
        Uri.parse(url),
        headers: {
          'User-Agent':
              'Mozilla/5.0 (compatible; AeraBot/1.0; +https://aera.app)',
          'Accept': 'text/html,application/xhtml+xml',
        },
      ).timeout(const Duration(seconds: 6));

      if (res.statusCode >= 200 && res.statusCode < 400 && res.body.isNotEmpty) {
        final parsed = _parseHtml(url, res.body, fallbackHost);
        _memory[url] = parsed;
        try {
          await Hive.box(AppConstants.hiveBoxCache)
              .put('link_preview:$url', jsonEncode(parsed.toJson()));
        } catch (_) {}
        return parsed;
      }
    } catch (_) {}

    _memory[url] = fallback;
    return fallback;
  }

  LinkPreviewData _parseHtml(String url, String html, String fallbackHost) {
    String decodeEntities(String s) => s
        .replaceAll('&amp;', '&')
        .replaceAll('&quot;', '"')
        .replaceAll('&#39;', "'")
        .replaceAll('&lt;', '<')
        .replaceAll('&gt;', '>')
        .replaceAll(RegExp(r'\s+'), ' ')
        .trim();

    String meta(String key) {
      final patterns = [
        RegExp(
          '<meta[^>]+(?:property|name)=["\']$key["\'][^>]+content=["\']([^"\']*)["\']',
          caseSensitive: false,
        ),
        RegExp(
          '<meta[^>]+content=["\']([^"\']*)["\'][^>]+(?:property|name)=["\']$key["\']',
          caseSensitive: false,
        ),
      ];
      for (final p in patterns) {
        final m = p.firstMatch(html);
        if (m != null && (m.group(1)?.trim().isNotEmpty ?? false)) {
          return decodeEntities(m.group(1)!);
        }
      }
      return '';
    }

    var title = meta('og:title');
    if (title.isEmpty) title = meta('twitter:title');
    if (title.isEmpty) {
      final t = RegExp(
        r'<title[^>]*>([^<]+)</title>',
        caseSensitive: false,
      ).firstMatch(html);
      if (t != null) title = decodeEntities(t.group(1) ?? '');
    }
    if (title.isEmpty) title = fallbackHost.isNotEmpty ? fallbackHost : url;

    var desc = meta('og:description');
    if (desc.isEmpty) desc = meta('twitter:description');
    if (desc.isEmpty) desc = meta('description');

    var image = meta('og:image');
    if (image.isEmpty) image = meta('twitter:image');
    if (image.isNotEmpty && !image.startsWith('http')) {
      final base = Uri.tryParse(url);
      if (base != null) {
        image = base.resolve(image).toString();
      } else {
        image = '';
      }
    }

    var siteName = meta('og:site_name');
    if (siteName.isEmpty) siteName = fallbackHost;

    return LinkPreviewData(
      url: url,
      title: title,
      description: desc,
      imageUrl: image,
      siteName: siteName,
    );
  }

  Future<void> openUrl(String rawUrl) async {
    final uri = Uri.tryParse(rawUrl.trim());
    if (uri == null) return;
    try {
      await launchUrl(
        uri,
        mode: kIsWeb
            ? LaunchMode.platformDefault
            : LaunchMode.externalApplication,
      );
    } catch (_) {}
  }
}
