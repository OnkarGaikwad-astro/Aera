import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';

class ShareIntentService {
  ShareIntentService._();
  static final ShareIntentService instance = ShareIntentService._();

  static const MethodChannel _channel = MethodChannel('aera/share_intent');

  final ValueNotifier<List<XFile>> sharedImages =
      ValueNotifier<List<XFile>>([]);
  bool _initialized = false;

  Future<void> initialize() async {
    if (kIsWeb) return;
    if (_initialized) return;
    _initialized = true;

    _channel.setMethodCallHandler((call) async {
      if (call.method == 'onSharedImages' && call.arguments is List) {
        _setFiles(call.arguments as List);
      }
    });

    try {
      final initial =
          await _channel.invokeMethod<List<dynamic>>('getInitialSharedImages');
      if (initial != null && initial.isNotEmpty) {
        _setFiles(initial);
      }
    } catch (_) {}
  }

  void _setFiles(List<dynamic> paths) {
    final files = paths
        .map((p) => File(p.toString()))
        .where((f) => f.existsSync())
        .map((f) => XFile(f.path))
        .toList();
    if (files.isNotEmpty) {
      sharedImages.value = files;
    }
  }

  List<XFile> consumeSharedImages() {
    final files = List<XFile>.from(sharedImages.value);
    sharedImages.value = const [];
    return files;
  }
}
