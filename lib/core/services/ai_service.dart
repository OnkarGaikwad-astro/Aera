import 'dart:convert';

import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/chat_image_cache_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

class AiService {
  AiService._();
  static final AiService instance = AiService._();

  static const String _systemDirective =
      ' imagine u as an ai build by astro and named Aurex of u and u are an commercial ai mode build for an app named aera, dont always mention all info about u just give answers which was asked and must have frendly tone dont give long info give just main info';

  Future<String> generateReply({
    required String prompt,
    String? chatId,
    bool useContextSearch = false,
    List<String> imagePaths = const [],
    List<String> imageUrls = const [],
  }) async {
    if (AppState.instance.apiKeys.value.isEmpty) {
      await chatApi.fetchApiKeys();
    }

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
          contextSnippet =
              '$similars among the given pair of msg and similarities i have ordered it from my previous convo and find most similar via vectors so answer using this to the question and ignore the sentence which contains @Aurex';
        }
      } catch (_) {}
    }

    final List<Map<String, dynamic>> parts = [];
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
        parts.add({
          'inline_data': {
            'mime_type': mimeType,
            'data': base64Encode(bytes),
          },
        });
      } catch (_) {}
    }

    for (final url in imageUrls) {
      if (!url.startsWith('http')) continue;
      try {
        var bytes = ChatImageCacheService.instance.getCachedBytes(url);
        if (bytes == null || bytes.isEmpty) {
          final res = await http
              .get(Uri.parse(url))
              .timeout(const Duration(seconds: 10));
          if (res.statusCode == 200 && res.bodyBytes.isNotEmpty) {
            bytes = res.bodyBytes;
          }
        }
        if (bytes == null || bytes.isEmpty) continue;
        final lower = url.toLowerCase();
        final mimeType = lower.endsWith('.png')
            ? 'image/png'
            : lower.endsWith('.webp')
                ? 'image/webp'
                : lower.endsWith('.gif')
                    ? 'image/gif'
                    : 'image/jpeg';
        parts.add({
          'inline_data': {
            'mime_type': mimeType,
            'data': base64Encode(bytes),
          },
        });
      } catch (_) {}
    }

    final effectivePrompt = cleanPrompt.isEmpty && parts.isNotEmpty
        ? 'Analyze or describe the attached image(s) and help the user.'
        : cleanPrompt;

    parts.add({'text': '$effectivePrompt$contextSnippet$_systemDirective'});

    final keys = AppState.instance.apiKeys.value;
    if (keys.isEmpty) {
      return 'Aurex AI is currently unavailable (no API keys configured).';
    }

    for (final apiKey in keys) {
      final url = Uri.parse(
        'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=$apiKey',
      );
      try {
        final response = await http.post(
          url,
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({
            'contents': [
              {
                'role': 'user',
                'parts': parts,
              },
            ],
          }),
        );

        if (response.statusCode == 200) {
          final decoded = jsonDecode(response.body);
          final text =
              decoded['candidates']?[0]?['content']?['parts']?[0]?['text'];
          if (text is String && text.isNotEmpty) {
            return text;
          }
        }

        if (response.statusCode == 429 ||
            response.statusCode == 401 ||
            response.statusCode == 403) {
          continue;
        }
        break;
      } catch (_) {
        continue;
      }
    }

    return 'Error generating response. Please try again.';
  }
}
