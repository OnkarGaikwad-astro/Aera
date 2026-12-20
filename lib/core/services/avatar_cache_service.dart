import 'dart:async';
import 'dart:typed_data';

import 'package:aera/core/constants/app_constants.dart';
import 'package:hive_flutter/hive_flutter.dart';
import 'package:http/http.dart' as http;

class AvatarCacheService {
  AvatarCacheService._();
  static final AvatarCacheService instance = AvatarCacheService._();

  static const String _keyPrefix = 'avatar_bytes_';
  static const int _maxAvatarBytes = 512 * 1024;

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
          .timeout(const Duration(seconds: 10));
      if (response.statusCode == 200 &&
          response.bodyBytes.isNotEmpty &&
          response.bodyBytes.length <= _maxAvatarBytes) {
        final bytes = response.bodyBytes;
        _memoryCache[url] = bytes;
        await Hive.box(AppConstants.hiveBoxCache).put('$_keyPrefix$url', bytes);
      }
    } catch (_) {
      // Offline or unreachable; keep existing cache if any.
    } finally {
      _inFlight.remove(url);
    }
  }

  Future<void> cacheContactsAvatars(Map<String, dynamic> contactsData) async {
    final urls = <String>{AppConstants.defaultAvatarUrl};
    final list = contactsData['contacts'];
    if (list is List) {
      for (final item in list) {
        if (item is! Map) continue;
        for (final field in const ['profile_pic', 'image', 'photoUrl', 'avatar']) {
          final val = item[field]?.toString().trim() ?? '';
          if (val.startsWith('http')) {
            urls.add(val);
          }
        }
      }
    }

    await Future.wait(urls.map(cacheUrl));
  }
}
