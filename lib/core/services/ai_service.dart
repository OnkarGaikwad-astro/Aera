import 'dart:convert';

import 'package:aera/core/constants/app_constants.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

class AiService {
  AiService._();
  static final AiService instance = AiService._();

  Future<String> generateReply({
    required String prompt,
    String? chatId,
    bool useContextSearch = false,
    List<String> imagePaths = const [],
    List<String> imageUrls = const [],
  }) async {
    final cleanPrompt = prompt.replaceAll('@Aurex', '').trim();

    String contextSnippet = '';
    if (useContextSearch && chatId != null && cleanPrompt.isNotEmpty) {
      try {
        final similars = await Supabase.instance.client
            .from('messages')
            .select('msg')
            .eq('chat_id', chatId)
            .filter('msg', 'ilike', '%$cleanPrompt%')
            .limit(10);
        if (similars.isNotEmpty) {
          contextSnippet = '$similars';
        }
      } catch (_) {}
    }

    final inlineImages = <Map<String, String>>[];
    for (final path in imagePaths) {
      try {
        final bytes = await XFile(path).readAsBytes();
        if (bytes.isEmpty) continue;
        final lower = path.toLowerCase();
        final mimeType = lower.endsWith('.png')
            ? 'image/png'
            : lower.endsWith('.webp')
                ? 'image/webp'
                : lower.endsWith('.gif')
                    ? 'image/gif'
                    : 'image/jpeg';
        inlineImages.add({
          'mime_type': mimeType,
          'data': base64Encode(bytes),
        });
      } catch (_) {}
    }

    try {
      final response = await http
          .post(
            Uri.parse(AppConstants.aurexServerUrl),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              'prompt': cleanPrompt,
              'chat_id': chatId ?? '',
              'use_context_search': useContextSearch,
              'context_snippet': contextSnippet,
              'image_urls': imageUrls,
              'inline_images': inlineImages,
            }),
          )
          .timeout(const Duration(seconds: 45));

      if (response.statusCode == 200) {
        final decoded = jsonDecode(response.body);
        final reply = decoded['reply'];
        if (reply is String && reply.trim().isNotEmpty) {
          return reply.trim();
        }
      }
    } catch (_) {}

    return 'Error generating response. Please try again.';
  }
}
