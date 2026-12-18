import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';
import 'package:media_scanner/media_scanner.dart';
import 'package:permission_handler/permission_handler.dart';

class MediaService {
  MediaService._();
  static final MediaService instance = MediaService._();

  final ImagePicker _picker = ImagePicker();

  Future<File?> pickImageFromGallery({int imageQuality = 25}) async {
    final XFile? image = await _picker.pickImage(
      imageQuality: imageQuality,
      source: ImageSource.gallery,
    );
    if (image == null) return null;
    return File(image.path);
  }

  Future<String> uploadImageFile(File imageFile) async {
    final bytes = await imageFile.readAsBytes();
    return chatApi.uploadImageBase64(base64Encode(bytes));
  }

  Future<bool> saveImageToGallery(String imageUrl) async {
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
