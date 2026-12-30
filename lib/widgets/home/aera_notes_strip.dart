import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/notes_service.dart';
import 'package:aera/screens/chat/chat_page.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

/// Compact Instagram-style 24-hour status notes strip for Home.
/// Zero media egress — text only.
class AeraNotesStrip extends StatelessWidget {
  final List<Map<String, dynamic>> contacts;
  final Map<String, bool> onlineUsers;
  final void Function(Map<String, dynamic> contact)? onOpenContact;

  const AeraNotesStrip({
    super.key,
    required this.contacts,
    this.onlineUsers = const {},
    this.onOpenContact,
  });

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final myEmail = AuthService.instance.currentEmail ?? '';
    final myName = AuthService.instance.currentDisplayName;
    final myAvatar = AuthService.instance.currentPhotoUrl.isNotEmpty
        ? AuthService.instance.currentPhotoUrl
        : AppConstants.defaultAvatarUrl;

    return ValueListenableBuilder<Map<String, AeraNote>>(
      valueListenable: NotesService.instance.notes,
      builder: (_, notesMap, _) {
        final myNote = notesMap[myEmail];
        final contactById = <String, Map<String, dynamic>>{};
        for (final ct in contacts) {
          if (ct['group'] == true) continue;
          final cid = (ct['id'] ?? ct['user_id'])?.toString() ?? '';
          if (cid.isNotEmpty) contactById[cid] = ct;
        }

        final friendNotes = notesMap.values
            .where((n) =>
                n.userId != myEmail &&
                !n.isExpired &&
                contactById.containsKey(n.userId))
            .toList()
          ..sort((a, b) {
            final aOn = onlineUsers[a.userId] == true;
            final bOn = onlineUsers[b.userId] == true;
            if (aOn == bOn) return 0;
            return aOn ? -1 : 1;
          });

        final notedIds = friendNotes.map((n) => n.userId).toSet();
        final onlineOnlyContacts = contactById.entries
            .where((e) =>
                e.key != myEmail &&
                !notedIds.contains(e.key) &&
                onlineUsers[e.key] == true)
            .map((e) => e.value)
            .toList();

        return SizedBox(
          height: 112,
          child: ListView.separated(
            scrollDirection: Axis.horizontal,
            physics: const BouncingScrollPhysics(),
            padding: const EdgeInsets.fromLTRB(12, 8, 12, 6),
            itemCount: 1 + friendNotes.length + onlineOnlyContacts.length,
            separatorBuilder: (_, _) => const SizedBox(width: 12),
            itemBuilder: (_, idx) {
              if (idx == 0) {
                return _NoteAvatarItem(
                  avatarUrl: myAvatar,
                  name: 'Your note',
                  bubbleText: (myNote != null && !myNote.isExpired)
                      ? myNote.text
                      : 'Note…',
                  isPlaceholder: myNote == null || myNote.isExpired,
                  isMe: true,
                  isOnline: false,
                  surfaceColor: c.surface,
                  borderColor: c.border,
                  textColor: c.textPrimary,
                  subColor: c.textSecondary,
                  onTap: () => _openComposeNoteSheet(
                    context,
                    myEmail: myEmail,
                    myName: myName.isNotEmpty ? myName : myEmail,
                    myAvatar: myAvatar,
                    existing: (myNote != null && !myNote.isExpired)
                        ? myNote.text
                        : '',
                  ),
                );
              }
              if (idx <= friendNotes.length) {
                final note = friendNotes[idx - 1];
                final firstName =
                    note.userName.trim().split(RegExp(r'\s+')).first;
                return _NoteAvatarItem(
                  avatarUrl: note.avatarUrl,
                  name: firstName,
                  bubbleText: note.text,
                  isPlaceholder: false,
                  isMe: false,
                  isOnline: onlineUsers[note.userId] == true,
                  surfaceColor: c.surface,
                  borderColor: c.border,
                  textColor: c.textPrimary,
                  subColor: c.textSecondary,
                  onTap: () => _openViewNoteSheet(context, note),
                );
              }

              final ct = onlineOnlyContacts[idx - 1 - friendNotes.length];
              final cid = (ct['id'] ?? ct['user_id'])?.toString() ?? '';
              final fullName = (ct['name']?.toString() ?? cid).trim();
              final firstName = fullName.split(RegExp(r'\s+')).first;
              final avatar = ct['profile_pic']?.toString() ??
                  ct['image']?.toString() ??
                  ct['avatar']?.toString() ??
                  AppConstants.defaultAvatarUrl;
              return _NoteAvatarItem(
                avatarUrl: avatar,
                name: firstName,
                bubbleText: '',
                isPlaceholder: true,
                isMe: false,
                isOnline: true,
                showBubble: false,
                surfaceColor: c.surface,
                borderColor: c.border,
                textColor: c.textPrimary,
                subColor: c.textSecondary,
                onTap: () {
                  HapticFeedback.selectionClick();
                  if (onOpenContact != null) {
                    onOpenContact!(ct);
                  } else if (cid.isNotEmpty) {
                    Navigator.push(
                      context,
                      MaterialPageRoute(
                        builder: (_) => ChatPage(contactId: cid),
                      ),
                    );
                  }
                },
              );
            },
          ),
        );
      },
    );
  }

  void _openComposeNoteSheet(
    BuildContext context, {
    required String myEmail,
    required String myName,
    required String myAvatar,
    required String existing,
  }) {
    HapticFeedback.selectionClick();
    final c = AppThemeColors.of(context);
    final controller = TextEditingController(text: existing);

    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: c.surface,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(22)),
      ),
      builder: (sheetCtx) => Padding(
        padding: EdgeInsets.fromLTRB(
          20,
          12,
          20,
          MediaQuery.viewInsetsOf(sheetCtx).bottom + 20,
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
              'Share a note',
              style: GoogleFonts.josefinSans(
                fontSize: 18,
                fontWeight: FontWeight.w700,
                color: c.textPrimary,
              ),
            ),
            const SizedBox(height: 3),
            Text(
              'Friends see this above your chats for 24 hours.',
              style: GoogleFonts.spaceGrotesk(
                fontSize: 12,
                color: c.textSecondary,
              ),
            ),
            const SizedBox(height: 14),
            TextField(
              controller: controller,
              autofocus: true,
              maxLength: NotesService.maxLength,
              style: GoogleFonts.josefinSans(
                color: c.textPrimary,
                fontSize: 15,
              ),
              decoration: InputDecoration(
                hintText: 'What’s on your mind?',
                hintStyle: GoogleFonts.josefinSans(color: c.textSecondary),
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
                focusedBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(14),
                  borderSide: BorderSide(color: c.buttonBg, width: 1.3),
                ),
              ),
            ),
            const SizedBox(height: 10),
            Row(
              children: [
                if (existing.isNotEmpty) ...[
                  Expanded(
                    child: OutlinedButton(
                      onPressed: () {
                        NotesService.instance.clearNote(myEmail);
                        Navigator.pop(sheetCtx);
                      },
                      style: OutlinedButton.styleFrom(
                        foregroundColor: const Color(0xFFD96B6B),
                        side: const BorderSide(color: Color(0xFFD96B6B)),
                        padding: const EdgeInsets.symmetric(vertical: 12),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(14),
                        ),
                      ),
                      child: Text(
                        'Delete',
                        style: GoogleFonts.josefinSans(
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 10),
                ],
                Expanded(
                  child: ElevatedButton(
                    onPressed: () {
                      NotesService.instance.setNote(
                        userId: myEmail,
                        userName: myName,
                        avatarUrl: myAvatar,
                        text: controller.text,
                      );
                      Navigator.pop(sheetCtx);
                    },
                    style: ElevatedButton.styleFrom(
                      backgroundColor: c.buttonBg,
                      foregroundColor: c.buttonFg,
                      elevation: 0,
                      padding: const EdgeInsets.symmetric(vertical: 12),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(14),
                      ),
                    ),
                    child: Text(
                      'Share',
                      style: GoogleFonts.josefinSans(
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  void _openViewNoteSheet(BuildContext context, AeraNote note) {
    HapticFeedback.selectionClick();
    final c = AppThemeColors.of(context);
    showModalBottomSheet<void>(
      context: context,
      backgroundColor: c.surface,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(22)),
      ),
      builder: (sheetCtx) => SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(20, 12, 20, 20),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Container(
                width: 38,
                height: 4,
                decoration: BoxDecoration(
                  color: c.border,
                  borderRadius: BorderRadius.circular(2),
                ),
              ),
              const SizedBox(height: 16),
              UserAvatar(
                imageUrl: note.avatarUrl,
                size: 56,
                borderRadius: 16,
              ),
              const SizedBox(height: 10),
              Text(
                note.userName,
                style: GoogleFonts.josefinSans(
                  fontSize: 16,
                  fontWeight: FontWeight.w700,
                  color: c.textPrimary,
                ),
              ),
              const SizedBox(height: 8),
              Container(
                width: double.infinity,
                padding: const EdgeInsets.symmetric(
                  horizontal: 16,
                  vertical: 12,
                ),
                decoration: BoxDecoration(
                  color: c.inputBg,
                  borderRadius: BorderRadius.circular(14),
                  border: Border.all(color: c.border),
                ),
                child: Text(
                  note.text,
                  textAlign: TextAlign.center,
                  style: GoogleFonts.josefinSans(
                    fontSize: 15,
                    color: c.textPrimary,
                  ),
                ),
              ),
              const SizedBox(height: 14),
              SizedBox(
                width: double.infinity,
                child: ElevatedButton.icon(
                  onPressed: () {
                    Navigator.pop(sheetCtx);
                    Navigator.push(
                      context,
                      MaterialPageRoute(
                        builder: (_) => ChatPage(contactId: note.userId),
                      ),
                    );
                  },
                  style: ElevatedButton.styleFrom(
                    backgroundColor: c.buttonBg,
                    foregroundColor: c.buttonFg,
                    elevation: 0,
                    padding: const EdgeInsets.symmetric(vertical: 12),
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(14),
                    ),
                  ),
                  icon: const Icon(Icons.reply_rounded, size: 18),
                  label: Text(
                    'Message ${note.userName.split(' ').first}',
                    style: GoogleFonts.josefinSans(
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
  }
}

class _NoteAvatarItem extends StatelessWidget {
  final String avatarUrl;
  final String name;
  final String bubbleText;
  final bool isPlaceholder;
  final bool isMe;
  final bool isOnline;
  final bool showBubble;
  final Color surfaceColor;
  final Color borderColor;
  final Color textColor;
  final Color subColor;
  final VoidCallback onTap;

  const _NoteAvatarItem({
    required this.avatarUrl,
    required this.name,
    required this.bubbleText,
    required this.isPlaceholder,
    required this.isMe,
    required this.surfaceColor,
    required this.borderColor,
    required this.textColor,
    required this.subColor,
    required this.onTap,
    this.isOnline = false,
    this.showBubble = true,
  });

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      onTap: onTap,
      child: SizedBox(
        width: 72,
        child: Stack(
          alignment: Alignment.topCenter,
          clipBehavior: Clip.none,
          children: [
            Positioned(
              top: 28,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Stack(
                    clipBehavior: Clip.none,
                    children: [
                      UserAvatar(
                        imageUrl: avatarUrl,
                        size: 48,
                        borderRadius: 15,
                      ),
                      if (isMe)
                        Positioned(
                          right: -3,
                          bottom: -3,
                          child: Container(
                            width: 18,
                            height: 18,
                            decoration: BoxDecoration(
                              color: AppThemeColors.of(context).buttonBg,
                              shape: BoxShape.circle,
                              border: Border.all(
                                color: AppThemeColors.of(context).background,
                                width: 1.8,
                              ),
                            ),
                            child: Icon(
                              isPlaceholder
                                  ? Icons.add_rounded
                                  : Icons.edit_rounded,
                              size: 11,
                              color: AppThemeColors.of(context).buttonFg,
                            ),
                          ),
                        )
                      else if (isOnline)
                        Positioned(
                          right: -2,
                          bottom: -2,
                          child: Container(
                            width: 13.5,
                            height: 13.5,
                            decoration: BoxDecoration(
                              color: const Color(0xFF22C55E),
                              shape: BoxShape.circle,
                              border: Border.all(
                                color: AppThemeColors.of(context).background,
                                width: 2,
                              ),
                            ),
                          ),
                        ),
                    ],
                  ),
                  const SizedBox(height: 5),
                  Text(
                    name,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 10.5,
                      fontWeight: FontWeight.w500,
                      color: subColor,
                    ),
                  ),
                ],
              ),
            ),
            if (showBubble && bubbleText.isNotEmpty)
              Positioned(
                top: 0,
                child: Container(
                  constraints: const BoxConstraints(maxWidth: 72),
                  padding: const EdgeInsets.symmetric(
                    horizontal: 7,
                    vertical: 4,
                  ),
                  decoration: BoxDecoration(
                    color: surfaceColor,
                    borderRadius: BorderRadius.circular(11),
                    border: Border.all(color: borderColor, width: 0.9),
                    boxShadow: [
                      BoxShadow(
                        color: Colors.black.withValues(alpha: 0.08),
                        blurRadius: 6,
                        offset: const Offset(0, 2),
                      ),
                    ],
                  ),
                  child: Text(
                    bubbleText,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    textAlign: TextAlign.center,
                    style: GoogleFonts.josefinSans(
                      fontSize: 9.5,
                      height: 1.15,
                      fontWeight:
                          isPlaceholder ? FontWeight.w400 : FontWeight.w600,
                      color: isPlaceholder ? subColor : textColor,
                    ),
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }
}
