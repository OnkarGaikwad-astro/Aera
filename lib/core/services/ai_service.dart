import 'dart:convert';

import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';

class AiService {
  AiService._();
  static final AiService instance = AiService._();

  /// Sends the prompt (plus optional reply context & images) to server `/aurex`.
  /// The server embeds the query with pgvector, retrieves similar past messages,
  /// calls Gemini, and writes Aurex's reply directly into Supabase.
  Future<bool> requestServerReply({
    required String prompt,
    required String chatId,
    required String senderId,
    String receiverId = '',
    bool isGroup = false,
    bool isChatbot = false,
    bool useContextSearch = true,
    String contextSnippet = '',
    String repliedMessage = '',
    String repliedSender = '',
    List<String> members = const [],
    List<String> imagePaths = const [],
    List<String> imageUrls = const [],
  }) async {
    final cleanPrompt = prompt
        .replaceAll(RegExp(r'@aurex\b', caseSensitive: false), '')
        .trim();

    final effectiveUseContext =
        useContextSearch && AppState.instance.aiContextEnabled.value;
    final includeImages = AppState.instance.aiAutoReplyImages.value;

    final inlineImages = <Map<String, String>>[];
    if (includeImages) {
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
              'use_context_search': effectiveUseContext,
              'context_snippet': effectiveUseContext ? contextSnippet : '',
              'replied_message': repliedMessage,
              'replied_sender': repliedSender,
              'image_urls': includeImages ? imageUrls : const <String>[],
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

  /// Searches messages in a chat by meaning using Supabase pgvector on the server.
  Future<List<Map<String, dynamic>>> semanticSearch({
    required String chatId,
    required String query,
    int? limit,
  }) async {
    final q = query.trim();
    if (chatId.isEmpty || q.isEmpty) return const [];
    if (!AppState.instance.semanticSearchEnabled.value) return const [];
    final effectiveLimit = limit ?? AppState.instance.semanticSearchLimit.value;
    try {
      final res = await http
          .post(
            Uri.parse(AppConstants.semanticSearchUrl),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              'chat_id': chatId,
              'query': q,
              'limit': effectiveLimit,
            }),
          )
          .timeout(const Duration(seconds: 15));
      if (res.statusCode == 200) {
        final decoded = jsonDecode(res.body);
        if (decoded is Map && decoded['results'] is List) {
          return (decoded['results'] as List)
              .whereType<Map>()
              .map((e) => Map<String, dynamic>.from(e))
              .toList();
        }
      }
    } catch (_) {}
    return const [];
  }
}
