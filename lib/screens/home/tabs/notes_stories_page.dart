import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/notes_service.dart';
import 'package:aera/core/services/stories_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/utils/contextual_reply_helper.dart';
import 'package:aera/widgets/cached_chat_image.dart';
import 'package:aera/widgets/local_image_preview.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:image_picker/image_picker.dart';

class NotesStoriesPage extends StatefulWidget {
  final List<Map<String, dynamic>> contacts;

  const NotesStoriesPage({super.key, required this.contacts});

  @override
  State<NotesStoriesPage> createState() => _NotesStoriesPageState();
}

class _NotesStoriesPageState extends State<NotesStoriesPage> {
  final ImagePicker _picker = ImagePicker();

  static const List<List<Color>> _storyGradients = [
    [Color(0xFF8B725E), Color(0xFF4F3E31)], // Royal Espresso
    [Color(0xFF1A3263), Color(0xFF0A0D1A)], // Deep Space
    [Color(0xFF1F4E5F), Color(0xFF0E2933)], // Midnight Teal
    [Color(0xFF27272A), Color(0xFF09090B)], // Obsidian Minimal
  ];

  void _showNoteEditor(AeraNote? existing) {
    final c = AppThemeColors.of(context);
    final ctrl = TextEditingController(text: existing?.text ?? '');
    final myEmail = AuthService.instance.currentEmail ?? '';
    final myName = AuthService.instance.currentDisplayName;
    final myAvatar = AuthService.instance.currentPhotoUrl;

    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: c.surface,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(24)),
      ),
      builder: (sheetCtx) => SafeArea(
        child: Padding(
          padding: EdgeInsets.fromLTRB(
            20,
            12,
            20,
            18 + MediaQuery.viewInsetsOf(sheetCtx).bottom,
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Center(
                child: Container(
                  width: 34,
                  height: 3.5,
                  decoration: BoxDecoration(
                    color: c.border,
                    borderRadius: BorderRadius.circular(2),
                  ),
                ),
              ),
              const SizedBox(height: 14),
              Text(
                existing == null ? 'Share a Note' : 'Update your Note',
                style: GoogleFonts.josefinSans(
                  fontSize: 19,
                  fontWeight: FontWeight.w700,
                  color: c.textPrimary,
                ),
              ),
              const SizedBox(height: 3),
              Text(
                'Visible for 24 hours',
                style: GoogleFonts.josefinSans(
                  fontSize: 12.5,
                  color: c.textSecondary,
                ),
              ),
              const SizedBox(height: 14),
              TextField(
                controller: ctrl,
                autofocus: true,
                maxLength: NotesService.maxLength,
                style: GoogleFonts.josefinSans(
                  color: c.textPrimary,
                  fontSize: 15,
                ),
                decoration: InputDecoration(
                  hintText: 'What are you up to?',
                  hintStyle: GoogleFonts.josefinSans(color: c.textSecondary),
                  counterStyle: TextStyle(color: c.textSecondary),
                  filled: true,
                  fillColor: c.inputBg,
                  border: OutlineInputBorder(
                    borderRadius: BorderRadius.circular(14),
                    borderSide: BorderSide.none,
                  ),
                ),
              ),
              const SizedBox(height: 10),
              Row(
                children: [
                  if (existing != null)
                    TextButton(
                      onPressed: () {
                        NotesService.instance.clearNote(myEmail);
                        Navigator.pop(sheetCtx);
                      },
                      child: Text(
                        'Clear',
                        style: GoogleFonts.josefinSans(
                          color: const Color(0xFFD96B6B),
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                  const Spacer(),
                  ElevatedButton(
                    style: ElevatedButton.styleFrom(
                      backgroundColor: c.buttonBg,
                      foregroundColor: c.buttonFg,
                      elevation: 0,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 22,
                        vertical: 11,
                      ),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                    onPressed: () {
                      NotesService.instance.setNote(
                        userId: myEmail,
                        userName: myName.isNotEmpty ? myName : myEmail,
                        avatarUrl: myAvatar,
                        text: ctrl.text,
                      );
                      Navigator.pop(sheetCtx);
                    },
                    child: Text(
                      'Share',
                      style: GoogleFonts.josefinSans(
                        fontSize: 14.5,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }

  void _showAddStorySheet() {
    final c = AppThemeColors.of(context);
    final ctrl = TextEditingController();
    int paletteIdx = c.isDark ? 1 : 0;
    XFile? selectedImage;
    bool uploading = false;

    Future<void> pickStoryImage(
      ImageSource source,
      void Function(void Function()) setSheetState,
    ) async {
      try {
        final file = await _picker.pickImage(
          source: source,
          maxWidth: 1080,
          maxHeight: 1920,
          imageQuality: 65,
        );
        if (file == null) return;
        setSheetState(() => selectedImage = file);
      } catch (_) {
        if (!mounted) return;
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Could not open camera or gallery'),
            duration: Duration(seconds: 2),
          ),
        );
      }
    }

    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: c.surface,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(24)),
      ),
      builder: (sheetCtx) => StatefulBuilder(
        builder: (ctx, setSheetState) {
          final grad = _storyGradients[paletteIdx];
          return SafeArea(
            child: Padding(
              padding: EdgeInsets.fromLTRB(
                18,
                12,
                18,
                18 + MediaQuery.viewInsetsOf(ctx).bottom,
              ),
              child: SingleChildScrollView(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Center(
                      child: Container(
                        width: 34,
                        height: 3.5,
                        decoration: BoxDecoration(
                          color: c.border,
                          borderRadius: BorderRadius.circular(2),
                        ),
                      ),
                    ),
                    const SizedBox(height: 14),
                    Text(
                      'New Story',
                      style: GoogleFonts.josefinSans(
                        fontSize: 20,
                        fontWeight: FontWeight.w700,
                        color: c.textPrimary,
                      ),
                    ),
                    const SizedBox(height: 12),
                    if (selectedImage != null) ...[
                      Stack(
                        children: [
                          ClipRRect(
                            borderRadius: BorderRadius.circular(18),
                            child: SizedBox(
                              height: 220,
                              width: double.infinity,
                              child: LocalImagePreview(
                                path: selectedImage!.path,
                                fit: BoxFit.cover,
                              ),
                            ),
                          ),
                          Positioned(
                            top: 8,
                            right: 8,
                            child: GestureDetector(
                              onTap: uploading
                                  ? null
                                  : () => setSheetState(
                                        () => selectedImage = null,
                                      ),
                              child: Container(
                                padding: const EdgeInsets.all(6),
                                decoration: BoxDecoration(
                                  color: Colors.black.withValues(alpha: 0.6),
                                  shape: BoxShape.circle,
                                ),
                                child: const Icon(
                                  Icons.close_rounded,
                                  color: Colors.white,
                                  size: 16,
                                ),
                              ),
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 10),
                      TextField(
                        controller: ctrl,
                        maxLength: 120,
                        style: GoogleFonts.josefinSans(color: c.textPrimary),
                        decoration: InputDecoration(
                          counterStyle: TextStyle(color: c.textSecondary),
                          hintText: 'Add a caption (optional)...',
                          hintStyle: GoogleFonts.josefinSans(
                            color: c.textSecondary,
                          ),
                          filled: true,
                          fillColor: c.inputBg,
                          border: OutlineInputBorder(
                            borderRadius: BorderRadius.circular(14),
                            borderSide: BorderSide.none,
                          ),
                        ),
                      ),
                    ] else ...[
                      Container(
                        height: 156,
                        padding: const EdgeInsets.all(18),
                        decoration: BoxDecoration(
                          borderRadius: BorderRadius.circular(18),
                          gradient: LinearGradient(
                            colors: grad,
                            begin: Alignment.topLeft,
                            end: Alignment.bottomRight,
                          ),
                        ),
                        alignment: Alignment.center,
                        child: TextField(
                          controller: ctrl,
                          maxLines: 4,
                          maxLength: 140,
                          textAlign: TextAlign.center,
                          style: GoogleFonts.josefinSans(
                            color: Colors.white,
                            fontSize: 18,
                            fontWeight: FontWeight.w600,
                          ),
                          cursorColor: Colors.white,
                          decoration: InputDecoration(
                            border: InputBorder.none,
                            counterStyle:
                                const TextStyle(color: Colors.white60),
                            hintText: 'Write a moment...',
                            hintStyle: GoogleFonts.josefinSans(
                              color: Colors.white60,
                              fontSize: 17,
                            ),
                          ),
                        ),
                      ),
                      const SizedBox(height: 12),
                      Row(
                        children: [
                          for (int i = 0; i < _storyGradients.length; i++)
                            GestureDetector(
                              onTap: () => setSheetState(() => paletteIdx = i),
                              child: Container(
                                width: 26,
                                height: 26,
                                margin: const EdgeInsets.only(right: 10),
                                decoration: BoxDecoration(
                                  shape: BoxShape.circle,
                                  gradient: LinearGradient(
                                    colors: _storyGradients[i],
                                  ),
                                  border: Border.all(
                                    color: paletteIdx == i
                                        ? c.textPrimary
                                        : Colors.transparent,
                                    width: 2,
                                  ),
                                ),
                              ),
                            ),
                        ],
                      ),
                    ],
                    const SizedBox(height: 12),
                    Row(
                      children: [
                        Expanded(
                          child: OutlinedButton.icon(
                            style: OutlinedButton.styleFrom(
                              foregroundColor: c.textPrimary,
                              side: BorderSide(color: c.border),
                              padding: const EdgeInsets.symmetric(vertical: 10),
                              shape: RoundedRectangleBorder(
                                borderRadius: BorderRadius.circular(12),
                              ),
                            ),
                            onPressed: uploading
                                ? null
                                : () => pickStoryImage(
                                      ImageSource.camera,
                                      setSheetState,
                                    ),
                            icon:
                                const Icon(Icons.camera_alt_outlined, size: 17),
                            label: Text(
                              'Camera',
                              style: GoogleFonts.josefinSans(
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                          ),
                        ),
                        const SizedBox(width: 10),
                        Expanded(
                          child: OutlinedButton.icon(
                            style: OutlinedButton.styleFrom(
                              foregroundColor: c.textPrimary,
                              side: BorderSide(color: c.border),
                              padding: const EdgeInsets.symmetric(vertical: 10),
                              shape: RoundedRectangleBorder(
                                borderRadius: BorderRadius.circular(12),
                              ),
                            ),
                            onPressed: uploading
                                ? null
                                : () => pickStoryImage(
                                      ImageSource.gallery,
                                      setSheetState,
                                    ),
                            icon: const Icon(
                              Icons.photo_library_outlined,
                              size: 17,
                            ),
                            label: Text(
                              selectedImage == null ? 'Gallery' : 'Change',
                              style: GoogleFonts.josefinSans(
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 12),
                    SizedBox(
                      height: 46,
                      child: ElevatedButton(
                        style: ElevatedButton.styleFrom(
                          backgroundColor: c.buttonBg,
                          foregroundColor: c.buttonFg,
                          elevation: 0,
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(14),
                          ),
                        ),
                        onPressed: uploading
                            ? null
                            : () async {
                                final text = ctrl.text.trim();
                                final file = selectedImage;
                                if (file == null && text.isEmpty) return;

                                final myEmail =
                                    AuthService.instance.currentEmail ?? '';
                                final myName =
                                    AuthService.instance.currentDisplayName;
                                final myAvatar =
                                    AuthService.instance.currentPhotoUrl;

                                if (file == null) {
                                  StoriesService.instance.addStory(
                                    userId: myEmail,
                                    userName:
                                        myName.isNotEmpty ? myName : myEmail,
                                    avatarUrl: myAvatar,
                                    text: text,
                                    paletteIndex: paletteIdx,
                                  );
                                  Navigator.pop(ctx);
                                  return;
                                }

                                setSheetState(() => uploading = true);
                                try {
                                  final bytes = await file.readAsBytes();
                                  final ext = file.name.contains('.')
                                      ? file.name.split('.').last
                                      : 'jpg';
                                  final url = await chatApi.uploadImageBytes(
                                    bytes,
                                    extension: ext,
                                  );
                                  StoriesService.instance.addStory(
                                    userId: myEmail,
                                    userName:
                                        myName.isNotEmpty ? myName : myEmail,
                                    avatarUrl: myAvatar,
                                    text: text,
                                    imageUrl: url,
                                    paletteIndex: paletteIdx,
                                  );
                                  if (ctx.mounted) Navigator.pop(ctx);
                                } catch (_) {
                                  setSheetState(() => uploading = false);
                                  if (mounted) {
                                    ScaffoldMessenger.of(context).showSnackBar(
                                      const SnackBar(
                                        content: Text('Failed to post story'),
                                        duration: Duration(seconds: 2),
                                      ),
                                    );
                                  }
                                }
                              },
                        child: uploading
                            ? SizedBox(
                                width: 16,
                                height: 16,
                                child: CircularProgressIndicator(
                                  strokeWidth: 2,
                                  color: c.buttonFg,
                                ),
                              )
                            : Text(
                                'Post Story',
                                style: GoogleFonts.josefinSans(
                                  fontSize: 15,
                                  fontWeight: FontWeight.w700,
                                ),
                              ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          );
        },
      ),
    );
  }

  void _openStoryViewer(List<AeraStory> list, int initialIndex) {
    HapticFeedback.selectionClick();
    Navigator.of(context).push(
      PageRouteBuilder<void>(
        opaque: true,
        transitionDuration: const Duration(milliseconds: 180),
        pageBuilder: (_, _, _) => _StoryViewerPage(
          stories: list,
          initialIndex: initialIndex,
          gradients: _storyGradients,
        ),
        transitionsBuilder: (_, anim, _, child) =>
            FadeTransition(opacity: anim, child: child),
      ),
    );
  }

  void _showNoteReplySheet(AeraNote note) {
    final c = AppThemeColors.of(context);
    final ctrl = TextEditingController();
    bool sending = false;

    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: c.surface,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(22)),
      ),
      builder: (sheetCtx) => StatefulBuilder(
        builder: (ctx, setSheetState) => SafeArea(
          child: Padding(
            padding: EdgeInsets.fromLTRB(
              18,
              12,
              18,
              16 + MediaQuery.viewInsetsOf(ctx).bottom,
            ),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Center(
                  child: Container(
                    width: 34,
                    height: 3.5,
                    decoration: BoxDecoration(
                      color: c.border,
                      borderRadius: BorderRadius.circular(2),
                    ),
                  ),
                ),
                const SizedBox(height: 12),
                Text(
                  'Reply to ${note.userName.split(' ').first}\'s note',
                  style: GoogleFonts.josefinSans(
                    fontSize: 16.5,
                    fontWeight: FontWeight.w700,
                    color: c.textPrimary,
                  ),
                ),
                const SizedBox(height: 6),
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 12,
                    vertical: 9,
                  ),
                  decoration: BoxDecoration(
                    color: c.inputBg,
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: Text(
                    '"${note.text}"',
                    style: GoogleFonts.josefinSans(
                      fontSize: 13.5,
                      fontStyle: FontStyle.italic,
                      color: c.textSecondary,
                    ),
                  ),
                ),
                const SizedBox(height: 12),
                Row(
                  children: [
                    Expanded(
                      child: TextField(
                        controller: ctrl,
                        autofocus: true,
                        style: GoogleFonts.josefinSans(color: c.textPrimary),
                        decoration: InputDecoration(
                          isDense: true,
                          hintText: 'Write a reply...',
                          hintStyle:
                              GoogleFonts.josefinSans(color: c.textSecondary),
                          filled: true,
                          fillColor: c.inputBg,
                          border: OutlineInputBorder(
                            borderRadius: BorderRadius.circular(14),
                            borderSide: BorderSide.none,
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(width: 8),
                    SizedBox(
                      height: 44,
                      width: 44,
                      child: ElevatedButton(
                        style: ElevatedButton.styleFrom(
                          padding: EdgeInsets.zero,
                          backgroundColor: c.buttonBg,
                          foregroundColor: c.buttonFg,
                          elevation: 0,
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(14),
                          ),
                        ),
                        onPressed: sending
                            ? null
                            : () async {
                                final txt = ctrl.text.trim();
                                if (txt.isEmpty) return;
                                setSheetState(() => sending = true);
                                await sendContextualChatReply(
                                  peerId: note.userId,
                                  peerName: note.userName,
                                  quotedLabel: 'Note: ${note.text}',
                                  replyText: txt,
                                );
                                if (ctx.mounted) Navigator.pop(ctx);
                                if (mounted) {
                                  ScaffoldMessenger.of(context).showSnackBar(
                                    SnackBar(
                                      content: Text(
                                        'Sent reply to ${note.userName.split(' ').first}',
                                      ),
                                      duration: const Duration(seconds: 2),
                                    ),
                                  );
                                }
                              },
                        child: sending
                            ? SizedBox(
                                width: 15,
                                height: 15,
                                child: CircularProgressIndicator(
                                  strokeWidth: 2,
                                  color: c.buttonFg,
                                ),
                              )
                            : const Icon(Icons.send_rounded, size: 18),
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  String _elapsedFromExpiry(int expiresAtMs) {
    final createdAtMs = expiresAtMs - NotesService.ttlMs;
    final diff = DateTime.now().millisecondsSinceEpoch - createdAtMs;
    if (diff < 60000) return 'Just now';
    final mins = diff ~/ 60000;
    if (mins < 60) return '${mins}m ago';
    final hrs = mins ~/ 60;
    return '${hrs}h ago';
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final myEmail = AuthService.instance.currentEmail ?? '';
    final myAvatar = AuthService.instance.currentPhotoUrl;
    final dividerColor = c.isDark
        ? Colors.white.withValues(alpha: c.isAmoled ? 0.08 : 0.07)
        : kLightBorder.withValues(alpha: 0.55);

    return ListView(
      physics: const BouncingScrollPhysics(
        parent: AlwaysScrollableScrollPhysics(),
      ),
      padding: const EdgeInsets.fromLTRB(16, 18, 16, 100),
      children: [
        // Stories header
        Row(
          crossAxisAlignment: CrossAxisAlignment.center,
          children: [
            Text(
              'Stories',
              style: GoogleFonts.josefinSans(
                fontSize: 22,
                fontWeight: FontWeight.w700,
                color: c.textPrimary,
              ),
            ),
            const Spacer(),
            Material(
              color: c.buttonBg.withValues(alpha: c.isDark ? 0.2 : 0.12),
              borderRadius: BorderRadius.circular(18),
              child: InkWell(
                borderRadius: BorderRadius.circular(18),
                onTap: () {
                  HapticFeedback.selectionClick();
                  _showAddStorySheet();
                },
                child: Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 12,
                    vertical: 6,
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Icon(
                        Icons.add_rounded,
                        size: 16,
                        color: c.isDark ? Colors.white : kLightAppBar,
                      ),
                      const SizedBox(width: 4),
                      Text(
                        'New',
                        style: GoogleFonts.josefinSans(
                          fontSize: 12.5,
                          fontWeight: FontWeight.w700,
                          color: c.isDark ? Colors.white : kLightAppBar,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 12),

        // Stories rail (1 card per person, no count pill)
        ValueListenableBuilder<List<AeraStory>>(
          valueListenable: StoriesService.instance.stories,
          builder: (_, list, _) {
            return ValueListenableBuilder<Set<String>>(
              valueListenable: StoriesService.instance.viewedIds,
              builder: (_, viewed, _) {
                final byUser = <String, List<AeraStory>>{};
                for (final s in list) {
                  if (s.isExpired) continue;
                  byUser.putIfAbsent(s.userId, () => []).add(s);
                }
                final groups = byUser.values.toList()
                  ..sort(
                    (a, b) =>
                        b.first.createdAtMs.compareTo(a.first.createdAtMs),
                  );

                return SizedBox(
                  height: 168,
                  child: ListView.separated(
                    scrollDirection: Axis.horizontal,
                    physics: const BouncingScrollPhysics(),
                    itemCount: groups.length + 1,
                    separatorBuilder: (_, _) => const SizedBox(width: 10),
                    itemBuilder: (_, idx) {
                      if (idx == 0) {
                        return Material(
                          color: c.surface,
                          borderRadius: BorderRadius.circular(18),
                          clipBehavior: Clip.antiAlias,
                          child: InkWell(
                            onTap: () {
                              HapticFeedback.selectionClick();
                              _showAddStorySheet();
                            },
                            child: Container(
                              width: 108,
                              decoration: BoxDecoration(
                                borderRadius: BorderRadius.circular(18),
                                border: Border.all(color: dividerColor),
                              ),
                              child: Column(
                                mainAxisAlignment: MainAxisAlignment.center,
                                children: [
                                  Stack(
                                    clipBehavior: Clip.none,
                                    children: [
                                      UserAvatar(
                                        imageUrl: myAvatar,
                                        size: 50,
                                        borderRadius: 15,
                                      ),
                                      Positioned(
                                        right: -4,
                                        bottom: -4,
                                        child: Container(
                                          padding: const EdgeInsets.all(3),
                                          decoration: BoxDecoration(
                                            color: c.buttonBg,
                                            shape: BoxShape.circle,
                                            border: Border.all(
                                              color: c.surface,
                                              width: 2,
                                            ),
                                          ),
                                          child: Icon(
                                            Icons.add_rounded,
                                            size: 12,
                                            color: c.buttonFg,
                                          ),
                                        ),
                                      ),
                                    ],
                                  ),
                                  const SizedBox(height: 11),
                                  Text(
                                    'Add',
                                    style: GoogleFonts.josefinSans(
                                      fontSize: 12.5,
                                      fontWeight: FontWeight.w600,
                                      color: c.textPrimary,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ),
                        );
                      }

                      final userStories = groups[idx - 1];
                      final st = userStories.first;
                      final chronological = userStories.reversed.toList();
                      final firstUnviewed = chronological
                          .indexWhere((s) => !viewed.contains(s.id));
                      final hasUnviewed = firstUnviewed != -1;
                      final grad = _storyGradients[st.paletteIndex];

                      return GestureDetector(
                        onTap: () => _openStoryViewer(
                          chronological,
                          hasUnviewed ? firstUnviewed : 0,
                        ),
                        child: Container(
                          width: 108,
                          padding: EdgeInsets.all(hasUnviewed ? 2.2 : 0),
                          decoration: BoxDecoration(
                            borderRadius: BorderRadius.circular(20),
                            border: hasUnviewed
                                ? Border.all(
                                    color: c.isDark
                                        ? (c.isAmoled ? Colors.white : kAccent)
                                        : kLightAppBar,
                                    width: 1.8,
                                  )
                                : null,
                          ),
                          child: Container(
                            clipBehavior: Clip.antiAlias,
                            decoration: BoxDecoration(
                              borderRadius: BorderRadius.circular(17.5),
                              gradient: LinearGradient(
                                colors: grad,
                                begin: Alignment.topLeft,
                                end: Alignment.bottomRight,
                              ),
                            ),
                          child: Stack(
                            fit: StackFit.expand,
                            children: [
                              if (st.isPhoto)
                                CachedChatImage(
                                  imageUrl: st.imageUrl,
                                  fit: BoxFit.cover,
                                ),
                              Container(
                                decoration: BoxDecoration(
                                  gradient: LinearGradient(
                                    begin: Alignment.topCenter,
                                    end: Alignment.bottomCenter,
                                    colors: [
                                      Colors.black.withValues(alpha: 0.16),
                                      Colors.black.withValues(alpha: 0.58),
                                    ],
                                  ),
                                ),
                              ),
                              Padding(
                                padding: const EdgeInsets.all(9),
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Container(
                                      padding: const EdgeInsets.all(1.6),
                                      decoration: BoxDecoration(
                                        borderRadius: BorderRadius.circular(10),
                                        border: Border.all(
                                          color: hasUnviewed
                                              ? Colors.white
                                              : Colors.white38,
                                          width: hasUnviewed ? 1.8 : 1.0,
                                        ),
                                      ),
                                      child: UserAvatar(
                                        imageUrl: st.avatarUrl,
                                        size: 26,
                                        borderRadius: 8,
                                      ),
                                    ),
                                    const Spacer(),
                                    if (!st.isPhoto && st.text.isNotEmpty) ...[
                                      Text(
                                        st.text,
                                        maxLines: 3,
                                        overflow: TextOverflow.ellipsis,
                                        style: GoogleFonts.josefinSans(
                                          color: Colors.white,
                                          fontSize: 11,
                                          fontWeight: FontWeight.w600,
                                          height: 1.25,
                                        ),
                                      ),
                                      const SizedBox(height: 5),
                                    ],
                                    Text(
                                      st.userName.split(' ').first,
                                      maxLines: 1,
                                      overflow: TextOverflow.ellipsis,
                                      style: GoogleFonts.exo2(
                                        color: Colors.white,
                                        fontSize: 11,
                                        fontWeight: FontWeight.w600,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    );
                    },
                  ),
                );
              },
            );
          },
        ),
        const SizedBox(height: 26),

        // Notes section header
        Text(
          'Notes',
          style: GoogleFonts.josefinSans(
            fontSize: 22,
            fontWeight: FontWeight.w700,
            color: c.textPrimary,
          ),
        ),
        const SizedBox(height: 10),
        ValueListenableBuilder<Map<String, AeraNote>>(
          valueListenable: NotesService.instance.notes,
          builder: (_, noteMap, _) {
            final myNote = noteMap[myEmail];
            final others = noteMap.values
                .where((n) => !n.isExpired && n.userId != myEmail)
                .toList();

            return Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                // Whole-row tappable status composer
                Material(
                  color: c.surface,
                  borderRadius: BorderRadius.circular(16),
                  clipBehavior: Clip.antiAlias,
                  child: InkWell(
                    onTap: () {
                      HapticFeedback.selectionClick();
                      _showNoteEditor(myNote);
                    },
                    child: Padding(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 14,
                        vertical: 12,
                      ),
                      child: Row(
                        children: [
                          UserAvatar(
                            imageUrl: myAvatar,
                            size: 40,
                            borderRadius: 12,
                          ),
                          const SizedBox(width: 12),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  myNote != null ? 'Your Note' : 'Share a thought',
                                  style: GoogleFonts.exo2(
                                    fontSize: 11.5,
                                    fontWeight: FontWeight.w600,
                                    color: c.textSecondary,
                                  ),
                                ),
                                const SizedBox(height: 2),
                                Text(
                                  myNote?.text ?? 'Tap to post a 24h note...',
                                  style: GoogleFonts.josefinSans(
                                    fontSize: 14.5,
                                    fontWeight: myNote != null
                                        ? FontWeight.w600
                                        : FontWeight.w400,
                                    color: myNote != null
                                        ? c.textPrimary
                                        : c.textSecondary,
                                  ),
                                ),
                              ],
                            ),
                          ),
                          Icon(
                            myNote == null
                                ? Icons.add_rounded
                                : Icons.edit_outlined,
                            size: 19,
                            color: c.textSecondary,
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 10),
                if (others.isEmpty)
                  Padding(
                    padding: const EdgeInsets.symmetric(vertical: 28),
                    child: Text(
                      'No friend notes right now',
                      textAlign: TextAlign.center,
                      style: GoogleFonts.josefinSans(
                        fontSize: 13.5,
                        color: c.textSecondary,
                      ),
                    ),
                  )
                else
                  for (int i = 0; i < others.length; i++) ...[
                    Padding(
                      padding: const EdgeInsets.symmetric(
                        vertical: 11,
                        horizontal: 4,
                      ),
                      child: Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          UserAvatar(
                            imageUrl: others[i].avatarUrl,
                            size: 40,
                            borderRadius: 12,
                          ),
                          const SizedBox(width: 12),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Row(
                                  children: [
                                    Flexible(
                                      child: Text(
                                        others[i].userName,
                                        maxLines: 1,
                                        overflow: TextOverflow.ellipsis,
                                        style: GoogleFonts.josefinSans(
                                          fontSize: 14.5,
                                          fontWeight: FontWeight.w700,
                                          color: c.textPrimary,
                                        ),
                                      ),
                                    ),
                                    const SizedBox(width: 6),
                                    Text(
                                      _elapsedFromExpiry(others[i].expiresAtMs),
                                      style: GoogleFonts.exo2(
                                        fontSize: 11,
                                        color: c.textSecondary,
                                      ),
                                    ),
                                  ],
                                ),
                                const SizedBox(height: 3),
                                Text(
                                  others[i].text,
                                  style: GoogleFonts.josefinSans(
                                    fontSize: 14.5,
                                    height: 1.3,
                                    color: c.textPrimary.withValues(alpha: 0.9),
                                  ),
                                ),
                              ],
                            ),
                          ),
                          const SizedBox(width: 8),
                          Material(
                            color: c.buttonBg.withValues(
                              alpha: c.isDark ? 0.2 : 0.12,
                            ),
                            borderRadius: BorderRadius.circular(14),
                            child: InkWell(
                              borderRadius: BorderRadius.circular(14),
                              onTap: () {
                                HapticFeedback.selectionClick();
                                _showNoteReplySheet(others[i]);
                              },
                              child: Padding(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 11,
                                  vertical: 6,
                                ),
                                child: Text(
                                  'Reply',
                                  style: GoogleFonts.josefinSans(
                                    fontSize: 12,
                                    fontWeight: FontWeight.w700,
                                    color: c.isDark
                                        ? Colors.white
                                        : kLightAppBar,
                                  ),
                                ),
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                    if (i < others.length - 1)
                      Divider(
                        height: 1,
                        indent: 56,
                        color: dividerColor,
                      ),
                  ],
              ],
            );
          },
        ),
      ],
    );
  }
}

class _StoryViewerPage extends StatefulWidget {
  final List<AeraStory> stories;
  final int initialIndex;
  final List<List<Color>> gradients;

  const _StoryViewerPage({
    required this.stories,
    required this.initialIndex,
    required this.gradients,
  });

  @override
  State<_StoryViewerPage> createState() => _StoryViewerPageState();
}

class _StoryViewerPageState extends State<_StoryViewerPage>
    with SingleTickerProviderStateMixin {
  late int _index;
  late final AnimationController _controller;
  final TextEditingController _replyCtrl = TextEditingController();
  final FocusNode _replyFocus = FocusNode();
  bool _sendingReply = false;

  @override
  void initState() {
    super.initState();
    _index = widget.initialIndex;
    _controller = AnimationController(
      vsync: this,
      duration: const Duration(seconds: 6),
    )..addStatusListener((status) {
        if (status == AnimationStatus.completed && mounted) {
          _next();
        }
      });
    _replyFocus.addListener(() {
      if (!mounted) return;
      if (_replyFocus.hasFocus) {
        _controller.stop();
      } else if (_controller.value < 1.0) {
        _controller.forward();
      }
    });
    _startCurrent();
  }

  Future<void> _sendReply(AeraStory story) async {
    final text = _replyCtrl.text.trim();
    if (text.isEmpty || _sendingReply) return;
    setState(() => _sendingReply = true);
    await sendContextualChatReply(
      peerId: story.userId,
      peerName: story.userName,
      quotedLabel: story.text.isNotEmpty
          ? 'Story: ${story.text}'
          : 'Story photo',
      quotedImageUrl: story.isPhoto ? story.imageUrl : null,
      replyText: text,
    );
    if (!mounted) return;
    _replyCtrl.clear();
    _replyFocus.unfocus();
    setState(() => _sendingReply = false);
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('Replied to ${story.userName.split(' ').first}'),
        duration: const Duration(seconds: 2),
      ),
    );
  }

  void _startCurrent() {
    StoriesService.instance.markViewed(widget.stories[_index].id);
    _controller
      ..reset()
      ..forward();
  }

  void _next() {
    if (_index < widget.stories.length - 1) {
      setState(() => _index += 1);
      _startCurrent();
    } else {
      Navigator.of(context).pop();
    }
  }

  void _prev() {
    if (_index > 0) {
      setState(() => _index -= 1);
      _startCurrent();
    } else {
      _startCurrent();
    }
  }

  @override
  void dispose() {
    _replyFocus.dispose();
    _replyCtrl.dispose();
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final story = widget.stories[_index];
    final grad = widget.gradients[story.paletteIndex];
    final myEmail = AuthService.instance.currentEmail ?? '';
    final canReply = story.userId != myEmail;

    return Scaffold(
      backgroundColor: Colors.black,
      body: GestureDetector(
        onTapUp: (d) {
          if (_replyFocus.hasFocus) {
            _replyFocus.unfocus();
            return;
          }
          final w = MediaQuery.sizeOf(context).width;
          if (d.globalPosition.dx < w * 0.35) {
            _prev();
          } else {
            _next();
          }
        },
        child: Container(
          decoration: BoxDecoration(
            gradient: LinearGradient(
              colors: grad,
              begin: Alignment.topLeft,
              end: Alignment.bottomRight,
            ),
          ),
          child: Stack(
            fit: StackFit.expand,
            children: [
              if (story.isPhoto)
                CachedChatImage(
                  imageUrl: story.imageUrl,
                  fit: BoxFit.contain,
                ),
              if (!story.isPhoto && story.text.isNotEmpty)
                Center(
                  child: Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 28),
                    child: Text(
                      story.text,
                      textAlign: TextAlign.center,
                      style: GoogleFonts.josefinSans(
                        color: Colors.white,
                        fontSize: 24,
                        fontWeight: FontWeight.w600,
                        height: 1.35,
                      ),
                    ),
                  ),
                ),
              SafeArea(
                child: Padding(
                  padding: EdgeInsets.fromLTRB(
                    14,
                    10,
                    14,
                    12 + MediaQuery.viewInsetsOf(context).bottom,
                  ),
                  child: Column(
                    children: [
                      Row(
                        children: List.generate(widget.stories.length, (i) {
                          return Expanded(
                            child: Padding(
                              padding:
                                  const EdgeInsets.symmetric(horizontal: 2),
                              child: AnimatedBuilder(
                                animation: _controller,
                                builder: (_, _) {
                                  final val = i < _index
                                      ? 1.0
                                      : (i == _index ? _controller.value : 0.0);
                                  return ClipRRect(
                                    borderRadius: BorderRadius.circular(4),
                                    child: LinearProgressIndicator(
                                      value: val,
                                      minHeight: 3,
                                      backgroundColor: Colors.white24,
                                      valueColor:
                                          const AlwaysStoppedAnimation<Color>(
                                        Colors.white,
                                      ),
                                    ),
                                  );
                                },
                              ),
                            ),
                          );
                        }),
                      ),
                      const SizedBox(height: 12),
                      Row(
                        children: [
                          UserAvatar(
                            imageUrl: story.avatarUrl,
                            size: 36,
                            borderRadius: 11,
                          ),
                          const SizedBox(width: 10),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  story.userName,
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                  style: GoogleFonts.josefinSans(
                                    color: Colors.white,
                                    fontSize: 15.5,
                                    fontWeight: FontWeight.w700,
                                    shadows: const [
                                      Shadow(
                                        color: Colors.black54,
                                        blurRadius: 8,
                                      ),
                                    ],
                                  ),
                                ),
                                Text(
                                  () {
                                    final diff = DateTime.now()
                                            .millisecondsSinceEpoch -
                                        story.createdAtMs;
                                    if (diff < 60000) return 'Just now';
                                    final mins = diff ~/ 60000;
                                    if (mins < 60) return '${mins}m ago';
                                    return '${mins ~/ 60}h ago';
                                  }(),
                                  style: GoogleFonts.exo2(
                                    color: Colors.white70,
                                    fontSize: 11,
                                  ),
                                ),
                              ],
                            ),
                          ),
                          IconButton(
                            icon: const Icon(
                              Icons.close_rounded,
                              color: Colors.white,
                            ),
                            onPressed: () => Navigator.of(context).pop(),
                          ),
                        ],
                      ),
                      const Spacer(),
                      if (story.isPhoto && story.text.isNotEmpty) ...[
                        Container(
                          width: double.infinity,
                          padding: const EdgeInsets.symmetric(
                            horizontal: 16,
                            vertical: 10,
                          ),
                          decoration: BoxDecoration(
                            color: Colors.black.withValues(alpha: 0.56),
                            borderRadius: BorderRadius.circular(14),
                          ),
                          child: Text(
                            story.text,
                            textAlign: TextAlign.center,
                            style: GoogleFonts.josefinSans(
                              color: Colors.white,
                              fontSize: 15,
                            ),
                          ),
                        ),
                        const SizedBox(height: 10),
                      ],
                      if (canReply)
                        GestureDetector(
                          onTap: () {},
                          child: Container(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 14,
                              vertical: 4,
                            ),
                            decoration: BoxDecoration(
                              color: Colors.black.withValues(alpha: 0.5),
                              borderRadius: BorderRadius.circular(24),
                              border: Border.all(color: Colors.white24),
                            ),
                            child: Row(
                              children: [
                                Expanded(
                                  child: TextField(
                                    controller: _replyCtrl,
                                    focusNode: _replyFocus,
                                    textInputAction: TextInputAction.send,
                                    onSubmitted: (_) => _sendReply(story),
                                    style: GoogleFonts.josefinSans(
                                      color: Colors.white,
                                      fontSize: 14.5,
                                    ),
                                    cursorColor: Colors.white,
                                    decoration: InputDecoration(
                                      isDense: true,
                                      border: InputBorder.none,
                                      hintText: 'Reply to story...',
                                      hintStyle: GoogleFonts.josefinSans(
                                        color: Colors.white60,
                                        fontSize: 14,
                                      ),
                                    ),
                                  ),
                                ),
                                IconButton(
                                  icon: _sendingReply
                                      ? const SizedBox(
                                          width: 16,
                                          height: 16,
                                          child: CircularProgressIndicator(
                                            strokeWidth: 2,
                                            color: Colors.white,
                                          ),
                                        )
                                      : const Icon(
                                          Icons.send_rounded,
                                          color: Colors.white,
                                          size: 20,
                                        ),
                                  onPressed: _sendingReply
                                      ? null
                                      : () => _sendReply(story),
                                ),
                              ],
                            ),
                          ),
                        ),
                    ],
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
