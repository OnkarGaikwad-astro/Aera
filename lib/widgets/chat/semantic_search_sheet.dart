import 'dart:async';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/ai_service.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

Future<void> showSemanticSearchSheet(
  BuildContext context, {
  required String chatId,
  required ValueChanged<String> onSelectMessageId,
}) {
  final c = AppThemeColors.of(context);
  return showModalBottomSheet(
    context: context,
    isScrollControlled: true,
    backgroundColor: c.isDark ? kSurface : Colors.white,
    shape: const RoundedRectangleBorder(
      borderRadius: BorderRadius.vertical(top: Radius.circular(22)),
    ),
    builder: (_) => _SemanticSearchSheet(
      chatId: chatId,
      onSelectMessageId: onSelectMessageId,
    ),
  );
}

class _SemanticSearchSheet extends StatefulWidget {
  final String chatId;
  final ValueChanged<String> onSelectMessageId;

  const _SemanticSearchSheet({
    required this.chatId,
    required this.onSelectMessageId,
  });

  @override
  State<_SemanticSearchSheet> createState() => _SemanticSearchSheetState();
}

class _SemanticSearchSheetState extends State<_SemanticSearchSheet> {
  final TextEditingController _controller = TextEditingController();
  Timer? _debounce;
  bool _loading = false;
  bool _searched = false;
  List<Map<String, dynamic>> _results = const [];

  @override
  void dispose() {
    _debounce?.cancel();
    _controller.dispose();
    super.dispose();
  }

  void _onChanged(String val) {
    _debounce?.cancel();
    final q = val.trim();
    if (q.isEmpty) {
      setState(() {
        _results = const [];
        _searched = false;
        _loading = false;
      });
      return;
    }
    _debounce = Timer(const Duration(milliseconds: 420), () => _runSearch(q));
  }

  Future<void> _runSearch(String query) async {
    setState(() {
      _loading = true;
      _searched = true;
    });
    final res = await AiService.instance.semanticSearch(
      chatId: widget.chatId,
      query: query,
    );
    if (!mounted) return;
    setState(() {
      _results = res;
      _loading = false;
    });
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final bottomInset = MediaQuery.viewInsetsOf(context).bottom;

    return Padding(
      padding: EdgeInsets.fromLTRB(16, 12, 16, 16 + bottomInset),
      child: ConstrainedBox(
        constraints: BoxConstraints(
          maxHeight: MediaQuery.sizeOf(context).height * 0.72,
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Center(
              child: Container(
                width: 36,
                height: 4,
                decoration: BoxDecoration(
                  color: c.textSecondary.withValues(alpha: 0.3),
                  borderRadius: BorderRadius.circular(2),
                ),
              ),
            ),
            const SizedBox(height: 14),
            Row(
              children: [
                Icon(Icons.auto_awesome_rounded, size: 18, color: kAccent),
                const SizedBox(width: 8),
                Text(
                  'Search by meaning',
                  style: GoogleFonts.josefinSans(
                    fontSize: 17,
                    fontWeight: FontWeight.w600,
                    color: c.textPrimary,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 10),
            TextField(
              controller: _controller,
              autofocus: true,
              textInputAction: TextInputAction.search,
              onChanged: _onChanged,
              onSubmitted: (v) {
                if (v.trim().isNotEmpty) _runSearch(v.trim());
              },
              style: GoogleFonts.josefinSans(color: c.textPrimary),
              decoration: InputDecoration(
                hintText: 'Ask or describe what you are looking for...',
                hintStyle: GoogleFonts.josefinSans(color: c.textSecondary),
                prefixIcon: Icon(Icons.search_rounded, color: c.textSecondary),
                suffixIcon: _controller.text.isNotEmpty
                    ? IconButton(
                        icon: const Icon(Icons.close_rounded, size: 18),
                        onPressed: () {
                          _controller.clear();
                          _onChanged('');
                        },
                      )
                    : null,
                filled: true,
                fillColor: c.isDark
                    ? Colors.white.withValues(alpha: 0.06)
                    : const Color(0xFFEEF3FA),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(14),
                  borderSide: BorderSide.none,
                ),
                contentPadding: const EdgeInsets.symmetric(
                  horizontal: 14,
                  vertical: 12,
                ),
              ),
            ),
            const SizedBox(height: 12),
            if (!AppState.instance.semanticSearchEnabled.value)
              Padding(
                padding: const EdgeInsets.symmetric(vertical: 22),
                child: Text(
                  'Semantic search is turned off in Settings → Semantic Search. Re-enable it to search messages by meaning.',
                  style: GoogleFonts.josefinSans(
                    fontSize: 13.5,
                    color: c.textSecondary,
                  ),
                ),
              )
            else if (_loading)
              const Padding(
                padding: EdgeInsets.symmetric(vertical: 28),
                child: Center(child: CircularProgressIndicator(strokeWidth: 2)),
              )
            else if (!_searched)
              Padding(
                padding: const EdgeInsets.symmetric(vertical: 18),
                child: Text(
                  'Powered by vector search. Finds messages with similar meaning even if exact words do not match.',
                  style: GoogleFonts.josefinSans(
                    fontSize: 13,
                    color: c.textSecondary,
                  ),
                ),
              )
            else if (_results.isEmpty)
              Padding(
                padding: const EdgeInsets.symmetric(vertical: 24),
                child: Center(
                  child: Text(
                    'No matching messages found',
                    style: GoogleFonts.josefinSans(
                      fontSize: 14,
                      color: c.textSecondary,
                    ),
                  ),
                ),
              )
            else
              Flexible(
                child: ListView.separated(
                  shrinkWrap: true,
                  itemCount: _results.length,
                  separatorBuilder: (_, _) => Divider(
                    height: 1,
                    color: c.border.withValues(alpha: 0.5),
                  ),
                  itemBuilder: (_, i) {
                    final r = _results[i];
                    final sender = r['sender_name']?.toString() ?? 'User';
                    final preview = MessageParser.formatLastMessagePreview(
                      r['msg']?.toString() ?? '',
                      type: r['type']?.toString(),
                    );
                    final simRaw = r['similarity'];
                    final simPct = simRaw is num
                        ? '${(simRaw * 100).round()}%'
                        : '';
                    final convoId = r['conversation_id']?.toString() ?? '';

                    return ListTile(
                      contentPadding: const EdgeInsets.symmetric(
                        horizontal: 4,
                        vertical: 4,
                      ),
                      onTap: convoId.isEmpty
                          ? null
                          : () {
                              HapticFeedback.selectionClick();
                              Navigator.pop(context);
                              widget.onSelectMessageId(convoId);
                            },
                      title: Row(
                        children: [
                          Expanded(
                            child: Text(
                              sender,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: GoogleFonts.exo2(
                                fontSize: 13,
                                fontWeight: FontWeight.w700,
                                color: c.textPrimary,
                              ),
                            ),
                          ),
                          if (simPct.isNotEmpty)
                            Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 7,
                                vertical: 2,
                              ),
                              decoration: BoxDecoration(
                                color: kAccent.withValues(alpha: 0.14),
                                borderRadius: BorderRadius.circular(10),
                              ),
                              child: Text(
                                simPct,
                                style: GoogleFonts.exo2(
                                  fontSize: 10.5,
                                  fontWeight: FontWeight.w700,
                                  color: kAccent,
                                ),
                              ),
                            ),
                        ],
                      ),
                      subtitle: Text(
                        preview,
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        style: GoogleFonts.josefinSans(
                          fontSize: 13.5,
                          color: c.textSecondary,
                        ),
                      ),
                    );
                  },
                ),
              ),
          ],
        ),
      ),
    );
  }
}
