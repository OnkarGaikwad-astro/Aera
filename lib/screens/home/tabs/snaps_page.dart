import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/snaps_service.dart';
import 'package:aera/core/services/sound_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/core/utils/contextual_reply_helper.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/screens/home/tabs/wisp_camera_sheet.dart';
import 'package:aera/widgets/cached_chat_image.dart';
import 'package:aera/widgets/local_image_preview.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:image_picker/image_picker.dart';

class SnapsPage extends StatefulWidget {
  final List<Map<String, dynamic>> contacts;

  const SnapsPage({super.key, required this.contacts});

  @override
  State<SnapsPage> createState() => _SnapsPageState();
}

class _SnapsPageState extends State<SnapsPage> {
  final ImagePicker _picker = ImagePicker();
  int _filter = 0; // 0: All, 1: New, 2: Sent

  String _timeAgo(int ms) {
    final diff = DateTime.now().millisecondsSinceEpoch - ms;
    final mins = (diff / 60000).floor();
    if (mins < 1) return 'Just now';
    if (mins < 60) return '${mins}m';
    final hrs = mins ~/ 60;
    return '${hrs}h';
  }

  Future<void> _pickAndCompose(ImageSource source) async {
    final directContacts = widget.contacts
        .where(
          (c) => c['group'] != true && (c['id']?.toString() ?? '').isNotEmpty,
        )
        .toList();
    if (directContacts.isEmpty) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Add a friend first to send a Wisp'),
          duration: Duration(seconds: 2),
        ),
      );
      return;
    }

    try {
      XFile? file;
      if (source == ImageSource.camera) {
        file = await Navigator.of(context).push<XFile>(
          MaterialPageRoute(builder: (_) => const WispCameraPage()),
        );
      } else {
        file = await _picker.pickImage(
          source: source,
          maxWidth: 1080,
          maxHeight: 1920,
          imageQuality: 62,
        );
      }
      if (file == null || !mounted) return;
      await _showSnapComposer(file, directContacts);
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

  Future<void> _showSnapComposer(
    XFile file,
    List<Map<String, dynamic>> friends,
  ) async {
    final c = AppThemeColors.of(context);
    final captionCtrl = TextEditingController();
    final selected = <String>{};
    bool sending = false;

    await showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: c.surface,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(24)),
      ),
      builder: (sheetCtx) => StatefulBuilder(
        builder: (ctx, setSheetState) {
          final bottomInset = MediaQuery.viewInsetsOf(ctx).bottom;
          return SafeArea(
            child: Padding(
              padding: EdgeInsets.fromLTRB(18, 12, 18, 18 + bottomInset),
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
                      'New Wisp',
                      style: GoogleFonts.josefinSans(
                        fontSize: 20,
                        fontWeight: FontWeight.w700,
                        color: c.textPrimary,
                      ),
                    ),
                    const SizedBox(height: 12),
                    ClipRRect(
                      borderRadius: BorderRadius.circular(18),
                      child: SizedBox(
                        height: 230,
                        width: double.infinity,
                        child: LocalImagePreview(
                          path: file.path,
                          fit: BoxFit.cover,
                        ),
                      ),
                    ),
                    const SizedBox(height: 12),
                    TextField(
                      controller: captionCtrl,
                      maxLength: 80,
                      style: GoogleFonts.josefinSans(color: c.textPrimary),
                      decoration: InputDecoration(
                        counterStyle: TextStyle(
                          color: c.textSecondary,
                          fontSize: 11,
                        ),
                        hintText: 'Add a caption...',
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
                    const SizedBox(height: 8),
                    Text(
                      'Send to',
                      style: GoogleFonts.josefinSans(
                        fontSize: 13,
                        color: c.textSecondary,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    const SizedBox(height: 8),
                    SizedBox(
                      height: 84,
                      child: ListView.separated(
                        scrollDirection: Axis.horizontal,
                        itemCount: friends.length,
                        separatorBuilder: (_, _) => const SizedBox(width: 12),
                        itemBuilder: (_, idx) {
                          final f = friends[idx];
                          final id = f['id'].toString();
                          final name =
                              (f['name']?.toString() ?? id).split(' ').first;
                          final avatar = f['profile_pic']?.toString() ??
                              f['image']?.toString() ??
                              '';
                          final isPicked = selected.contains(id);
                          return GestureDetector(
                            onTap: () {
                              HapticFeedback.selectionClick();
                              setSheetState(() {
                                if (isPicked) {
                                  selected.remove(id);
                                } else {
                                  selected.add(id);
                                }
                              });
                            },
                            child: SizedBox(
                              width: 58,
                              child: Column(
                                children: [
                                  AnimatedContainer(
                                    duration: const Duration(milliseconds: 140),
                                    padding: const EdgeInsets.all(2.2),
                                    decoration: BoxDecoration(
                                      borderRadius: BorderRadius.circular(16),
                                      border: Border.all(
                                        color: isPicked
                                            ? c.buttonBg
                                            : Colors.transparent,
                                        width: 2,
                                      ),
                                    ),
                                    child: Stack(
                                      children: [
                                        UserAvatar(
                                          imageUrl: avatar,
                                          size: 46,
                                          borderRadius: 13,
                                        ),
                                        if (isPicked)
                                          Positioned(
                                            right: 0,
                                            bottom: 0,
                                            child: Container(
                                              padding: const EdgeInsets.all(2),
                                              decoration: BoxDecoration(
                                                color: c.buttonBg,
                                                shape: BoxShape.circle,
                                              ),
                                              child: Icon(
                                                Icons.check_rounded,
                                                size: 11,
                                                color: c.buttonFg,
                                              ),
                                            ),
                                          ),
                                      ],
                                    ),
                                  ),
                                  const SizedBox(height: 4),
                                  Text(
                                    name,
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: GoogleFonts.josefinSans(
                                      fontSize: 11.5,
                                      color: c.textPrimary,
                                      fontWeight: isPicked
                                          ? FontWeight.w700
                                          : FontWeight.w500,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          );
                        },
                      ),
                    ),
                    const SizedBox(height: 12),
                    SizedBox(
                      height: 48,
                      child: ElevatedButton(
                        style: ElevatedButton.styleFrom(
                          backgroundColor: c.buttonBg,
                          foregroundColor: c.buttonFg,
                          elevation: 0,
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(14),
                          ),
                        ),
                        onPressed: (sending || selected.isEmpty)
                            ? null
                            : () async {
                                setSheetState(() => sending = true);
                                try {
                                  final bytes = await file.readAsBytes();
                                  final ext = file.name.contains('.')
                                      ? file.name.split('.').last
                                      : 'jpg';
                                  final url = await chatApi.uploadImageBytes(
                                    bytes,
                                    extension: ext,
                                  );
                                  final myEmail =
                                      AuthService.instance.currentEmail ?? '';
                                  final myName =
                                      AuthService.instance.currentDisplayName;
                                  final myAvatar =
                                      AuthService.instance.currentPhotoUrl;
                                  SnapsService.instance.sendSnap(
                                    senderId: myEmail,
                                    senderName:
                                        myName.isNotEmpty ? myName : myEmail,
                                    senderAvatar: myAvatar,
                                    recipientIds: selected.toList(),
                                    imageUrl: url,
                                    caption: captionCtrl.text,
                                  );
                                  if (ctx.mounted) Navigator.pop(ctx);
                                  if (mounted) {
                                    ScaffoldMessenger.of(context).showSnackBar(
                                      SnackBar(
                                        content: Text(
                                          'Wisp sent to ${selected.length} ${selected.length == 1 ? 'friend' : 'friends'}',
                                        ),
                                        duration: const Duration(seconds: 2),
                                      ),
                                    );
                                  }
                                } catch (_) {
                                  setSheetState(() => sending = false);
                                  if (mounted) {
                                    ScaffoldMessenger.of(context).showSnackBar(
                                      const SnackBar(
                                        content: Text('Failed to send Wisp'),
                                        duration: Duration(seconds: 2),
                                      ),
                                    );
                                  }
                                }
                              },
                        child: sending
                            ? SizedBox(
                                width: 17,
                                height: 17,
                                child: CircularProgressIndicator(
                                  strokeWidth: 2,
                                  color: c.buttonFg,
                                ),
                              )
                            : Text(
                                selected.isEmpty
                                    ? 'Select friends to send'
                                    : 'Send Wisp (${selected.length})',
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

  void _openSnapViewer(AeraSnap snap, {required bool isIncoming}) {
    HapticFeedback.selectionClick();
    if (isIncoming) {
      SnapsService.instance.markOpened(snap.id);
    }
    Navigator.of(context).push(
      PageRouteBuilder<void>(
        opaque: true,
        transitionDuration: const Duration(milliseconds: 180),
        pageBuilder: (_, _, _) => _SnapViewerPage(snap: snap),
        transitionsBuilder: (_, anim, _, child) =>
            FadeTransition(opacity: anim, child: child),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final myEmail = AuthService.instance.currentEmail ?? '';
    final dividerColor = c.isDark
        ? Colors.white.withValues(alpha: c.isAmoled ? 0.08 : 0.07)
        : kLightBorder.withValues(alpha: 0.55);

    return ListView(
      physics: const BouncingScrollPhysics(
        parent: AlwaysScrollableScrollPhysics(),
      ),
      padding: const EdgeInsets.fromLTRB(16, 18, 16, 100),
      children: [
        // Editorial header + compact actions
        Row(
          crossAxisAlignment: CrossAxisAlignment.end,
          children: [
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Wisp',
                    style: GoogleFonts.josefinSans(
                      fontSize: 26,
                      fontWeight: FontWeight.w700,
                      letterSpacing: 0.4,
                      color: c.textPrimary,
                      height: 1.05,
                    ),
                  ),
                  const SizedBox(height: 3),
                  Text(
                    'Fleeting moments, viewed once',
                    style: GoogleFonts.josefinSans(
                      fontSize: 13,
                      color: c.textSecondary,
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
        const SizedBox(height: 16),
        Row(
          children: [
            Expanded(
              child: _TactileActionPill(
                icon: Icons.camera_alt_rounded,
                label: 'Camera',
                bg: c.buttonBg,
                fg: c.buttonFg,
                onTap: () => _pickAndCompose(ImageSource.camera),
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: _TactileActionPill(
                icon: Icons.photo_library_outlined,
                label: 'Gallery',
                bg: c.surface,
                fg: c.textPrimary,
                borderColor: dividerColor,
                onTap: () => _pickAndCompose(ImageSource.gallery),
              ),
            ),
          ],
        ),
        const SizedBox(height: 22),

        // Interactive filter strip
        Row(
          children: [
            for (final item in const [(0, 'All'), (1, 'New'), (2, 'Sent')])
              Padding(
                padding: const EdgeInsets.only(right: 8),
                child: GestureDetector(
                  onTap: () {
                    HapticFeedback.selectionClick();
                    setState(() => _filter = item.$1);
                  },
                  child: AnimatedContainer(
                    duration: const Duration(milliseconds: 160),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 14,
                      vertical: 6,
                    ),
                    decoration: BoxDecoration(
                      color: _filter == item.$1
                          ? c.buttonBg
                          : Colors.transparent,
                      borderRadius: BorderRadius.circular(20),
                      border: Border.all(
                        color: _filter == item.$1
                            ? c.buttonBg
                            : dividerColor,
                      ),
                    ),
                    child: Text(
                      item.$2,
                      style: GoogleFonts.josefinSans(
                        fontSize: 12.5,
                        fontWeight: FontWeight.w600,
                        color: _filter == item.$1
                            ? c.buttonFg
                            : c.textSecondary,
                      ),
                    ),
                  ),
                ),
              ),
          ],
        ),
        const SizedBox(height: 12),

        // Hairline list of wisps (grouped into 1 thread per person)
        ValueListenableBuilder<List<AeraSnap>>(
          valueListenable: SnapsService.instance.snaps,
          builder: (_, allSnaps, _) {
            return ValueListenableBuilder<Set<String>>(
              valueListenable: SnapsService.instance.openedIds,
              builder: (_, opened, _) {
                final byPeer = <String, List<AeraSnap>>{};
                for (final s in allSnaps) {
                  if (s.isExpired) continue;
                  final isIn = s.recipientId == myEmail;
                  final isOut = s.senderId == myEmail;
                  if (!isIn && !isOut) continue;
                  final peerId = isIn ? s.senderId : s.recipientId;
                  byPeer.putIfAbsent(peerId, () => []).add(s);
                }

                final threads = byPeer.entries.where((entry) {
                  if (_filter == 1) {
                    return entry.value.any(
                      (s) => s.recipientId == myEmail && !opened.contains(s.id),
                    );
                  }
                  if (_filter == 2) {
                    return entry.value.any((s) => s.senderId == myEmail);
                  }
                  return true;
                }).toList()
                  ..sort((a, b) {
                    final aLatest = a.value.first.createdAtMs;
                    final bLatest = b.value.first.createdAtMs;
                    return bLatest.compareTo(aLatest);
                  });

                if (threads.isEmpty) {
                  return Padding(
                    padding: const EdgeInsets.symmetric(vertical: 48),
                    child: Column(
                      children: [
                        Icon(
                          Icons.blur_on_rounded,
                          size: 36,
                          color: c.textSecondary.withValues(alpha: 0.45),
                        ),
                        const SizedBox(height: 10),
                        Text(
                          _filter == 1
                              ? 'All caught up'
                              : (_filter == 2
                                  ? 'Nothing sent yet'
                                  : 'No Wisps yet'),
                          style: GoogleFonts.josefinSans(
                            fontSize: 15.5,
                            fontWeight: FontWeight.w600,
                            color: c.textPrimary.withValues(alpha: 0.8),
                          ),
                        ),
                        const SizedBox(height: 4),
                        Text(
                          'Share a moment with Camera or Gallery',
                          style: GoogleFonts.josefinSans(
                            fontSize: 12.5,
                            color: c.textSecondary,
                          ),
                        ),
                      ],
                    ),
                  );
                }

                return Column(
                  children: [
                    for (int i = 0; i < threads.length; i++) ...[
                      _buildWispThreadRow(
                        context,
                        peerId: threads[i].key,
                        snaps: threads[i].value,
                        myEmail: myEmail,
                        opened: opened,
                      ),
                      if (i < threads.length - 1)
                        Divider(
                          height: 1,
                          indent: 62,
                          color: dividerColor,
                        ),
                    ],
                  ],
                );
              },
            );
          },
        ),
      ],
    );
  }

  Widget _buildWispThreadRow(
    BuildContext context, {
    required String peerId,
    required List<AeraSnap> snaps,
    required String myEmail,
    required Set<String> opened,
  }) {
    final c = AppThemeColors.of(context);
    final latest = snaps.first;
    final unopenedIncoming = snaps
        .where((s) => s.recipientId == myEmail && !opened.contains(s.id))
        .toList();
    final isFresh = unopenedIncoming.isNotEmpty;
    final latestIsIncoming = latest.recipientId == myEmail;
    final latestOpened = opened.contains(latest.id);

    AeraSnap? replayableSnap;
    if (!isFresh) {
      for (final s in snaps) {
        if (s.recipientId == myEmail && SnapsService.instance.canReplay(s)) {
          replayableSnap = s;
          break;
        }
      }
    }

    final canOpen = isFresh || !latestIsIncoming;

    final peerName = latestIsIncoming
        ? latest.senderName
        : _resolveContactName(peerId);
    final peerAvatar = latestIsIncoming
        ? latest.senderAvatar
        : _resolveContactAvatar(peerId);

    final highlightColor = c.isDark
        ? const Color(0xFFFB7185)
        : const Color(0xFFB5455E);
    final statusColor = isFresh ? highlightColor : c.textSecondary;

    final String statusText;
    if (isFresh) {
      statusText = unopenedIncoming.length > 1
          ? '${unopenedIncoming.length} new Wisps · ${_timeAgo(unopenedIncoming.first.createdAtMs)}'
          : 'New Wisp · ${_timeAgo(unopenedIncoming.first.createdAtMs)}';
    } else if (replayableSnap != null) {
      statusText = 'Opened · ${_timeAgo(latest.createdAtMs)} · Hold to replay';
    } else if (latestIsIncoming) {
      statusText = 'Opened · ${_timeAgo(latest.createdAtMs)}';
    } else {
      statusText = latestOpened
          ? 'Opened · ${_timeAgo(latest.createdAtMs)}'
          : 'Sent · ${_timeAgo(latest.createdAtMs)}';
    }

    return Material(
      color: Colors.transparent,
      child: InkWell(
        borderRadius: BorderRadius.circular(14),
        onTap: canOpen
            ? () {
                if (isFresh) {
                  _openSnapViewer(
                    unopenedIncoming.first,
                    isIncoming: true,
                  );
                } else {
                  _openSnapViewer(latest, isIncoming: false);
                }
              }
            : null,
        onLongPress: replayableSnap != null
            ? () {
                final target = replayableSnap!;
                HapticFeedback.mediumImpact();
                SnapsService.instance.markReplayed(target.id);
                _openSnapViewer(target, isIncoming: false);
                if (mounted) {
                  setState(() {});
                }
              }
            : null,
        child: Padding(
          padding: const EdgeInsets.symmetric(vertical: 11, horizontal: 4),
          child: Row(
            children: [
              Container(
                padding: const EdgeInsets.all(2),
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(15),
                  border: Border.all(
                    color: isFresh ? highlightColor : Colors.transparent,
                    width: 2,
                  ),
                ),
                child: UserAvatar(
                  imageUrl: peerAvatar,
                  size: 44,
                  borderRadius: 12,
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      peerName,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.josefinSans(
                        fontSize: 15.5,
                        fontWeight: isFresh ? FontWeight.w700 : FontWeight.w600,
                        color: c.textPrimary,
                      ),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      statusText,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.exo2(
                        fontSize: 12,
                        fontWeight: isFresh ? FontWeight.w600 : FontWeight.w400,
                        color: statusColor,
                      ),
                    ),
                  ],
                ),
              ),
              if (isFresh)
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 11,
                    vertical: 5,
                  ),
                  decoration: BoxDecoration(
                    color: highlightColor,
                    borderRadius: BorderRadius.circular(16),
                  ),
                  child: Text(
                    'View',
                    style: GoogleFonts.josefinSans(
                      color: Colors.white,
                      fontSize: 12,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                )
              else if (canOpen)
                Icon(
                  Icons.chevron_right_rounded,
                  size: 19,
                  color: c.textSecondary.withValues(alpha: 0.6),
                ),
            ],
          ),
        ),
      ),
    );
  }

  String _resolveContactName(String email) {
    for (final ct in widget.contacts) {
      if (ct['id']?.toString() == email) {
        final n = ct['name']?.toString() ?? '';
        if (n.isNotEmpty) return n;
      }
    }
    return email.split('@').first;
  }

  String _resolveContactAvatar(String email) {
    for (final ct in widget.contacts) {
      if (ct['id']?.toString() == email) {
        final pic = ct['profile_pic']?.toString() ??
            ct['image']?.toString() ??
            ct['avatar']?.toString() ??
            '';
        if (pic.isNotEmpty) return pic;
      }
    }
    return '';
  }
}

class _TactileActionPill extends StatelessWidget {
  final IconData icon;
  final String label;
  final Color bg;
  final Color fg;
  final Color? borderColor;
  final VoidCallback onTap;

  const _TactileActionPill({
    required this.icon,
    required this.label,
    required this.bg,
    required this.fg,
    required this.onTap,
    this.borderColor,
  });

  @override
  Widget build(BuildContext context) {
    return Material(
      color: bg,
      borderRadius: BorderRadius.circular(14),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: () {
          HapticFeedback.selectionClick();
          onTap();
        },
        child: Container(
          height: 46,
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(14),
            border: borderColor != null ? Border.all(color: borderColor!) : null,
          ),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Icon(icon, size: 18, color: fg),
              const SizedBox(width: 8),
              Text(
                label,
                style: GoogleFonts.josefinSans(
                  fontSize: 14.5,
                  fontWeight: FontWeight.w700,
                  color: fg,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _SnapViewerPage extends StatefulWidget {
  final AeraSnap snap;

  const _SnapViewerPage({required this.snap});

  @override
  State<_SnapViewerPage> createState() => _SnapViewerPageState();
}

class _SnapViewerPageState extends State<_SnapViewerPage> {
  final TextEditingController _replyCtrl = TextEditingController();
  final FocusNode _replyFocus = FocusNode();
  bool _sendingReply = false;
  bool _savingToChat = false;
  bool _savedToChat = false;

  Future<void> _saveInChat() async {
    if (_savingToChat || _savedToChat) return;
    final myEmail = AuthService.instance.currentEmail ?? '';
    final peerId = widget.snap.senderId == myEmail
        ? widget.snap.recipientId
        : widget.snap.senderId;
    if (myEmail.isEmpty || peerId.isEmpty) return;

    setState(() => _savingToChat = true);
    try {
      final chatId = MessageParser.buildChatId(myEmail, peerId);
      final encoded = MessageParser.encodeImageMessage(
        widget.snap.imageUrl,
        widget.snap.caption,
        savedWisp: true,
      );
      HapticFeedback.lightImpact();
      SoundService.instance.playSendPop();
      await SyncQueueService.instance.enqueueDirectMessage(
        chatId: chatId,
        senderEmail: myEmail,
        receiverId: peerId,
        msg: encoded,
        type: 'image',
      );
      if (!mounted) return;
      setState(() {
        _savingToChat = false;
        _savedToChat = true;
      });
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Saved in chat'),
          duration: Duration(seconds: 2),
        ),
      );
    } catch (_) {
      if (!mounted) return;
      setState(() => _savingToChat = false);
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Could not save in chat'),
          duration: Duration(seconds: 2),
        ),
      );
    }
  }

  Future<void> _sendReply() async {
    final text = _replyCtrl.text.trim();
    if (text.isEmpty || _sendingReply) return;
    setState(() => _sendingReply = true);
    await sendContextualChatReply(
      peerId: widget.snap.senderId,
      peerName: widget.snap.senderName,
      quotedLabel: widget.snap.caption,
      quotedImageUrl: widget.snap.imageUrl,
      replyText: text,
      kind: 'wisp',
    );
    if (!mounted) return;
    _replyCtrl.clear();
    _replyFocus.unfocus();
    setState(() => _sendingReply = false);
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('Replied to ${widget.snap.senderName.split(' ').first}'),
        duration: const Duration(seconds: 2),
      ),
    );
    Navigator.of(context).pop();
  }

  @override
  void dispose() {
    _replyFocus.dispose();
    _replyCtrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final myEmail = AuthService.instance.currentEmail ?? '';
    final canReply = widget.snap.senderId != myEmail;

    return Scaffold(
      backgroundColor: Colors.black,
      body: GestureDetector(
        onTap: () {
          if (_replyFocus.hasFocus) {
            _replyFocus.unfocus();
          } else {
            Navigator.of(context).pop();
          }
        },
        child: Stack(
          fit: StackFit.expand,
          children: [
            CachedChatImage(
              imageUrl: widget.snap.imageUrl,
              fit: BoxFit.contain,
            ),
            // Subtle top & bottom scrims for crisp readability
            IgnorePointer(
              child: DecoratedBox(
                decoration: BoxDecoration(
                  gradient: LinearGradient(
                    begin: Alignment.topCenter,
                    end: Alignment.bottomCenter,
                    colors: [
                      Colors.black.withValues(alpha: 0.45),
                      Colors.transparent,
                      Colors.transparent,
                      Colors.black.withValues(alpha: 0.55),
                    ],
                    stops: const [0.0, 0.2, 0.72, 1.0],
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
                      children: [
                        UserAvatar(
                          imageUrl: widget.snap.senderAvatar,
                          size: 36,
                          borderRadius: 11,
                        ),
                        const SizedBox(width: 10),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                widget.snap.senderName,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: GoogleFonts.josefinSans(
                                  color: Colors.white,
                                  fontSize: 15.5,
                                  fontWeight: FontWeight.w700,
                                ),
                              ),
                              Text(
                                'View once',
                                style: GoogleFonts.exo2(
                                  color: Colors.white70,
                                  fontSize: 11,
                                ),
                              ),
                            ],
                          ),
                        ),
                        IconButton(
                          tooltip: _savedToChat ? 'Saved in chat' : 'Save in chat',
                          icon: _savingToChat
                              ? const SizedBox(
                                  width: 18,
                                  height: 18,
                                  child: CircularProgressIndicator(
                                    strokeWidth: 2,
                                    color: Colors.white,
                                  ),
                                )
                              : Icon(
                                  _savedToChat
                                      ? Icons.bookmark_rounded
                                      : Icons.bookmark_border_rounded,
                                  color: Colors.white,
                                  size: 22,
                                ),
                          onPressed: _saveInChat,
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
                    if (widget.snap.caption.isNotEmpty) ...[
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
                          widget.snap.caption,
                          textAlign: TextAlign.center,
                          style: GoogleFonts.josefinSans(
                            color: Colors.white,
                            fontSize: 15,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                      ),
                      const SizedBox(height: 10),
                    ],
                    if (canReply)
                      GestureDetector(
                        onTap: () {},
                        child: Row(
                          children: [
                            Expanded(
                              child: Container(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 14,
                                  vertical: 4,
                                ),
                                decoration: BoxDecoration(
                                  color: Colors.black.withValues(alpha: 0.52),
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
                                        onSubmitted: (_) => _sendReply(),
                                        style: GoogleFonts.josefinSans(
                                          color: Colors.white,
                                          fontSize: 14.5,
                                        ),
                                        cursorColor: Colors.white,
                                        decoration: InputDecoration(
                                          isDense: true,
                                          border: InputBorder.none,
                                          hintText: 'Reply to Wisp...',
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
                                      onPressed:
                                          _sendingReply ? null : _sendReply,
                                    ),
                                  ],
                                ),
                              ),
                            ),
                          ],
                        ),
                      ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
