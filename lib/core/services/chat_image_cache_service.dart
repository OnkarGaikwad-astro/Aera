import 'dart:async';
import 'dart:typed_data';

import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:hive_flutter/hive_flutter.dart';
import 'package:http/http.dart' as http;

class ChatImageCacheService {
  ChatImageCacheService._();
  static final ChatImageCacheService instance = ChatImageCacheService._();

  static const String _keyPrefix = 'chat_img_';
  static const int _maxImageBytes = 2 * 1024 * 1024;
  static const int _maxCachedCount = 120;

  final Map<String, Uint8List> _memoryCache = {};
  final Set<String> _inFlight = {};

  void loadFromCache() {
    final box = Hive.box(AppConstants.hiveBoxCache);
    for (final key in box.keys) {
      final k = key.toString();
      if (!k.startsWith(_keyPrefix)) continue;
      final url = k.substring(_keyPrefix.length);
      final raw = box.get(key);
      if (raw is Uint8List && raw.isNotEmpty) {
        _memoryCache[url] = raw;
      } else if (raw is List<int> && raw.isNotEmpty) {
        _memoryCache[url] = Uint8List.fromList(raw);
      }
    }
  }

  Uint8List? getCachedBytes(String url) {
    if (url.isEmpty) return null;
    final mem = _memoryCache[url];
    if (mem != null) return mem;

    final box = Hive.box(AppConstants.hiveBoxCache);
    final raw = box.get('$_keyPrefix$url');
    if (raw is Uint8List && raw.isNotEmpty) {
      _memoryCache[url] = raw;
      return raw;
    }
    if (raw is List<int> && raw.isNotEmpty) {
      final bytes = Uint8List.fromList(raw);
      _memoryCache[url] = bytes;
      return bytes;
    }
    return null;
  }

  Future<void> cacheUrl(String url) async {
    if (url.isEmpty || !url.startsWith('http')) return;
    if (_memoryCache.containsKey(url) || _inFlight.contains(url)) return;

    _inFlight.add(url);
    try {
      final response = await http
          .get(Uri.parse(url))
          .timeout(const Duration(seconds: 15));
      if (response.statusCode == 200 &&
          response.bodyBytes.isNotEmpty &&
          response.bodyBytes.length <= _maxImageBytes) {
        final bytes = response.bodyBytes;
        _memoryCache[url] = bytes;
        final box = Hive.box(AppConstants.hiveBoxCache);
        await _evictOldIfNeeded(box);
        await box.put('$_keyPrefix$url', bytes);
      }
    } catch (_) {
      // Offline or unreachable; ignore silently.
    } finally {
      _inFlight.remove(url);
    }
  }

  Future<void> _evictOldIfNeeded(Box box) async {
    final imgKeys =
        box.keys.where((k) => k.toString().startsWith(_keyPrefix)).toList();
    if (imgKeys.length < _maxCachedCount) return;
    final oldest = imgKeys.first;
    final url = oldest.toString().substring(_keyPrefix.length);
    _memoryCache.remove(url);
    await box.delete(oldest);
  }

  Future<void> cacheMessageImage(Map<String, dynamic> message) async {
    final type = message['type']?.toString();
    final raw = message['msg']?.toString() ?? '';
    if (type == 'temp' || raw.isEmpty) return;

    final parsed = type != 'reply'
        ? MessageParser.parseImageMessage(raw, type: type)
        : null;
    if (parsed != null && parsed.imageUrl.startsWith('http')) {
      await cacheUrl(parsed.imageUrl);
      return;
    }

    if (type == 'reply') {
      final reply = MessageParser.parseReplyMessage(raw);
      final quotedImg = MessageParser.parseImageMessage(reply.quotedBody);
      if (quotedImg != null && quotedImg.imageUrl.startsWith('http')) {
        await cacheUrl(quotedImg.imageUrl);
      }
    }
  }

  Future<void> cacheChatImages(Map<String, dynamic> chat) async {
    final msgs = chat['messages'];
    if (msgs is! List) return;
    final urls = <String>{};
    for (final m in msgs.reversed.take(25)) {
      if (m is! Map) continue;
      final type = m['type']?.toString();
      final raw = m['msg']?.toString() ?? '';
      if (type == 'temp' || raw.isEmpty) continue;
      final parsed = type != 'reply'
          ? MessageParser.parseImageMessage(raw, type: type)
          : null;
      if (parsed != null && parsed.imageUrl.startsWith('http')) {
        urls.add(parsed.imageUrl);
      }
    }
    await Future.wait(urls.map(cacheUrl));
  }

  Future<void> cacheAllChatsImages(Map<String, dynamic> chatsMap) async {
    final futures = <Future<void>>[];
    for (final entry in chatsMap.values) {
      if (entry is Map) {
        futures.add(cacheChatImages(Map<String, dynamic>.from(entry)));
      }
    }
    await Future.wait(futures);
  }
}
