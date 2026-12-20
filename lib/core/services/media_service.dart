import 'dart:io';

import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';
import 'package:media_scanner/media_scanner.dart';
import 'package:permission_handler/permission_handler.dart';

class MediaService {
  MediaService._();
  static final MediaService instance = MediaService._();

  final ImagePicker _picker = ImagePicker();

  Future<XFile?> pickImageFromGallery({int? imageQuality}) async {
    return _picker.pickImage(
      imageQuality: imageQuality ?? AppState.instance.imageQuality.value,
      source: ImageSource.gallery,
    );
  }

  Future<List<XFile>> pickMultipleImagesFromGallery({
    int? imageQuality,
  }) async {
    return _picker.pickMultiImage(
      imageQuality: imageQuality ?? AppState.instance.imageQuality.value,
    );
  }

  Future<String> uploadImageFile(XFile imageFile) async {
    final bytes = await imageFile.readAsBytes();
    final name = imageFile.name.isNotEmpty ? imageFile.name : imageFile.path;
    final dot = name.lastIndexOf('.');
    final ext = dot != -1 ? name.substring(dot + 1) : 'jpg';
    return chatApi.uploadImageBytes(bytes, extension: ext);
  }

  Future<bool> saveImageToGallery(String imageUrl) async {
    if (kIsWeb) return false;
    try {
      PermissionStatus status = await Permission.photos.request();
      if (!status.isGranted && !status.isLimited) {
        status = await Permission.storage.request();
      }
      if (!status.isGranted && !status.isLimited) {
        return false;
      }

      final response = await http.get(Uri.parse(imageUrl));
      if (response.statusCode != 200) return false;

      final Uint8List bytes = response.bodyBytes;
      final dir = Directory('/storage/emulated/0/Pictures/Aera');
      if (!await dir.exists()) {
        await dir.create(recursive: true);
      }
      final filePath =
          '${dir.path}/aera_${DateTime.now().millisecondsSinceEpoch}.jpg';
      final file = File(filePath);
      await file.writeAsBytes(bytes);
      await MediaScanner.loadMedia(path: filePath);
      return true;
    } catch (_) {
      return false;
    }
  }
}
