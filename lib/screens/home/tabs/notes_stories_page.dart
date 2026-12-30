import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/notes_service.dart';
import 'package:aera/core/services/stories_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/screens/chat/chat_page.dart';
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
                  width: 38,
                  height: 4,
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
                  fontSize: 18,
                  fontWeight: FontWeight.w700,
                  color: c.textPrimary,
                ),
              ),
              const SizedBox(height: 4),
              Text(
                'Visible to friends for 24 hours',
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
                    borderSide: BorderSide(color: c.border),
                  ),
                  enabledBorder: OutlineInputBorder(
                    borderRadius: BorderRadius.circular(14),
                    borderSide: BorderSide(color: c.border),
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
                        fontWeight: FontWeight.w600,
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
                        width: 38,
                        height: 4,
                        decoration: BoxDecoration(
                          color: c.border,
                          borderRadius: BorderRadius.circular(2),
                        ),
                      ),
                    ),
                    const SizedBox(height: 12),
                    Text(
                      'New 24h Story',
                      style: GoogleFonts.josefinSans(
                        fontSize: 18,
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
                          hintStyle:
                              GoogleFonts.josefinSans(color: c.textSecondary),
                          filled: true,
                          fillColor: c.inputBg,
                          border: OutlineInputBorder(
                            borderRadius: BorderRadius.circular(14),
                            borderSide: BorderSide(color: c.border),
                          ),
                          enabledBorder: OutlineInputBorder(
                            borderRadius: BorderRadius.circular(14),
                            borderSide: BorderSide(color: c.border),
                          ),
                        ),
                      ),
                    ] else ...[
                      Container(
                        height: 150,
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
                                width: 28,
                                height: 28,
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
                                    width: 2.2,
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
                                  fontWeight: FontWeight.w600,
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

  String _remainingTime(int expiresAtMs) {
    final diff = expiresAtMs - DateTime.now().millisecondsSinceEpoch;
    if (diff <= 0) return 'Expiring';
    final hrs = diff ~/ 3600000;
    if (hrs >= 1) return '${hrs}h left';
    final mins = (diff / 60000).ceil();
    return '${mins}m left';
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final myEmail = AuthService.instance.currentEmail ?? '';
    final myAvatar = AuthService.instance.currentPhotoUrl;

    return ListView(
      physics: const BouncingScrollPhysics(
        parent: AlwaysScrollableScrollPhysics(),
      ),
      padding: const EdgeInsets.fromLTRB(14, 14, 14, 100),
      children: [
        // 24h Stories row
        Row(
          children: [
            Text(
              'Stories',
              style: GoogleFonts.josefinSans(
                fontSize: 13.5,
                fontWeight: FontWeight.w700,
                letterSpacing: 0.4,
                color: c.textSecondary,
              ),
            ),
            const Spacer(),
            TextButton.icon(
              style: TextButton.styleFrom(
                visualDensity: VisualDensity.compact,
                foregroundColor: c.isDark ? kAccent : kLightAppBar,
              ),
              onPressed: _showAddStorySheet,
              icon: const Icon(Icons.add_circle_outline_rounded, size: 17),
              label: Text(
                'Add Story',
                style: GoogleFonts.josefinSans(
                  fontSize: 13,
                  fontWeight: FontWeight.w700,
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 6),
        ValueListenableBuilder<List<AeraStory>>(
          valueListenable: StoriesService.instance.stories,
          builder: (_, list, _) {
            return ValueListenableBuilder<Set<String>>(
              valueListenable: StoriesService.instance.viewedIds,
              builder: (_, viewed, _) {
            // Group active stories by userId so each person gets exactly 1 card.
            // Lists are kept newest-first for preview; opened chronologically.
            final byUser = <String, List<AeraStory>>{};
            for (final s in list) {
              if (s.isExpired) continue;
              byUser.putIfAbsent(s.userId, () => []).add(s);
            }
            final groups = byUser.values.toList()
              ..sort(
                (a, b) => b.first.createdAtMs.compareTo(a.first.createdAtMs),
              );

            return SizedBox(
              height: 152,
              child: ListView.separated(
                scrollDirection: Axis.horizontal,
                itemCount: groups.length + 1,
                separatorBuilder: (_, _) => const SizedBox(width: 10),
                itemBuilder: (_, idx) {
                  if (idx == 0) {
                    return GestureDetector(
                      onTap: _showAddStorySheet,
                      child: Container(
                        width: 102,
                        decoration: BoxDecoration(
                          color: c.surface,
                          borderRadius: BorderRadius.circular(18),
                          border: Border.all(
                            color: c.border.withValues(alpha: 0.9),
                          ),
                        ),
                        child: Column(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            Stack(
                              clipBehavior: Clip.none,
                              children: [
                                UserAvatar(
                                  imageUrl: myAvatar,
                                  size: 52,
                                  borderRadius: 16,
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
                                      size: 13,
                                      color: c.buttonFg,
                                    ),
                                  ),
                                ),
                              ],
                            ),
                            const SizedBox(height: 12),
                            Text(
                              'Your Story',
                              style: GoogleFonts.josefinSans(
                                fontSize: 12.5,
                                fontWeight: FontWeight.w600,
                                color: c.textPrimary,
                              ),
                            ),
                          ],
                        ),
                      ),
                    );
                  }

                  final userStories = groups[idx - 1];
                  final st = userStories.first; // latest story as card cover
                  final chronological = userStories.reversed.toList();
                  final firstUnviewed =
                      chronological.indexWhere((s) => !viewed.contains(s.id));
                  final hasUnviewed = firstUnviewed != -1;
                  final grad = _storyGradients[st.paletteIndex];
                  return GestureDetector(
                    onTap: () => _openStoryViewer(
                      chronological,
                      hasUnviewed ? firstUnviewed : 0,
                    ),
                    child: Container(
                      width: 102,
                      clipBehavior: Clip.antiAlias,
                      decoration: BoxDecoration(
                        borderRadius: BorderRadius.circular(18),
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
                                  Colors.black.withValues(alpha: 0.25),
                                  Colors.black.withValues(alpha: 0.55),
                                ],
                              ),
                            ),
                          ),
                          Padding(
                            padding: const EdgeInsets.all(9),
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Row(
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
                                    if (userStories.length > 1)
                                      Container(
                                        padding: const EdgeInsets.symmetric(
                                          horizontal: 6,
                                          vertical: 2,
                                        ),
                                        decoration: BoxDecoration(
                                          color: Colors.black.withValues(
                                            alpha: 0.52,
                                          ),
                                          borderRadius:
                                              BorderRadius.circular(10),
                                        ),
                                        child: Text(
                                          '${userStories.length}',
                                          style: GoogleFonts.exo2(
                                            color: Colors.white,
                                            fontSize: 10.5,
                                            fontWeight: FontWeight.w700,
                                          ),
                                        ),
                                      ),
                                  ],
                                ),
                                const Spacer(),
                                if (!st.isPhoto && st.text.isNotEmpty) ...[
                                  Text(
                                    st.text,
                                    maxLines: 3,
                                    overflow: TextOverflow.ellipsis,
                                    style: GoogleFonts.josefinSans(
                                      color: Colors.white,
                                      fontSize: 11.5,
                                      fontWeight: FontWeight.w600,
                                    ),
                                  ),
                                  const SizedBox(height: 6),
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
                  );
                },
              ),
            );
              },
            );
          },
        ),
        const SizedBox(height: 22),

        // Aera Notes section
        Text(
          'Aera Notes',
          style: GoogleFonts.josefinSans(
            fontSize: 13.5,
            fontWeight: FontWeight.w700,
            letterSpacing: 0.4,
            color: c.textSecondary,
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
              children: [
                // My note card
                Container(
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    color: c.surface,
                    borderRadius: BorderRadius.circular(18),
                    border: Border.all(
                      color: c.border.withValues(alpha: 0.85),
                    ),
                  ),
                  child: Row(
                    children: [
                      UserAvatar(
                        imageUrl: myAvatar,
                        size: 44,
                        borderRadius: 13,
                      ),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              'Your Note',
                              style: GoogleFonts.exo2(
                                fontSize: 11.5,
                                fontWeight: FontWeight.w600,
                                color: c.textSecondary,
                              ),
                            ),
                            const SizedBox(height: 2),
                            Text(
                              myNote?.text ?? 'Leave a 24h thought for friends',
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
                      IconButton(
                        icon: Icon(
                          myNote == null
                              ? Icons.edit_note_rounded
                              : Icons.edit_outlined,
                          color: c.isDark ? kAccent : kLightAppBar,
                        ),
                        onPressed: () => _showNoteEditor(myNote),
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 12),
                if (others.isEmpty)
                  Padding(
                    padding: const EdgeInsets.symmetric(vertical: 20),
                    child: Text(
                      'No friend notes right now',
                      style: GoogleFonts.josefinSans(
                        fontSize: 13.5,
                        color: c.textSecondary,
                      ),
                    ),
                  )
                else
                  ...others.map((note) {
                    return Container(
                      margin: const EdgeInsets.only(bottom: 10),
                      padding: const EdgeInsets.all(14),
                      decoration: BoxDecoration(
                        color: c.surface,
                        borderRadius: BorderRadius.circular(18),
                        border: Border.all(
                          color: c.border.withValues(alpha: 0.78),
                        ),
                      ),
                      child: Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          UserAvatar(
                            imageUrl: note.avatarUrl,
                            size: 42,
                            borderRadius: 13,
                          ),
                          const SizedBox(width: 12),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  '${note.userName} • ${_remainingTime(note.expiresAtMs)}',
                                  style: GoogleFonts.josefinSans(
                                    fontSize: 13.5,
                                    fontWeight: FontWeight.w700,
                                    color: c.textPrimary,
                                  ),
                                ),
                                const SizedBox(height: 3),
                                Text(
                                  note.text,
                                  style: GoogleFonts.josefinSans(
                                    fontSize: 14.5,
                                    color: c.textPrimary.withValues(alpha: 0.9),
                                  ),
                                ),
                              ],
                            ),
                          ),
                          TextButton(
                            style: TextButton.styleFrom(
                              visualDensity: VisualDensity.compact,
                              foregroundColor:
                                  c.isDark ? kAccent : kLightAppBar,
                            ),
                            onPressed: () {
                              Navigator.push(
                                context,
                                MaterialPageRoute(
                                  builder: (_) =>
                                      ChatPage(contactId: note.userId),
                                ),
                              );
                            },
                            child: Text(
                              'Reply',
                              style: GoogleFonts.josefinSans(
                                fontSize: 12.5,
                                fontWeight: FontWeight.w700,
                              ),
                            ),
                          ),
                        ],
                      ),
                    );
                  }),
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
    _startCurrent();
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
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final story = widget.stories[_index];
    final grad = widget.gradients[story.paletteIndex];

    return Scaffold(
      backgroundColor: Colors.black,
      body: GestureDetector(
        onTapUp: (d) {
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
                  padding: const EdgeInsets.fromLTRB(14, 10, 14, 16),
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
                            child: Text(
                              story.userName,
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
                      if (story.isPhoto && story.text.isNotEmpty)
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
