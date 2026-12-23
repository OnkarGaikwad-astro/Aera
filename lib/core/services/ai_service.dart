import 'dart:convert';

import 'package:aera/core/constants/app_constants.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

class AiService {
  AiService._();
  static final AiService instance = AiService._();

  /// Sends the prompt (and optional images) to the server `/aurex` endpoint.
  /// The server calls Gemini and writes Aurex's reply directly into Supabase.
  Future<bool> requestServerReply({
    required String prompt,
    required String chatId,
    required String senderId,
    String receiverId = '',
    bool isGroup = false,
    bool isChatbot = false,
    bool useContextSearch = false,
    List<String> members = const [],
    List<String> imagePaths = const [],
    List<String> imageUrls = const [],
  }) async {
    final cleanPrompt = prompt.replaceAll('@Aurex', '').trim();

    String contextSnippet = '';
    if (useContextSearch && chatId.isNotEmpty && cleanPrompt.isNotEmpty) {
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
              'chat_id': chatId,
              'sender_id': senderId,
              'receiver_id': receiverId,
              'is_group': isGroup,
              'is_chatbot': isChatbot,
              'members': members,
              'use_context_search': useContextSearch,
              'context_snippet': contextSnippet,
              'image_urls': imageUrls,
              'inline_images': inlineImages,
              'save_to_supabase': true,
            }),
          )
          .timeout(const Duration(seconds: 45));

      return response.statusCode == 200;
    } catch (_) {
      return false;
    }
  }
}
