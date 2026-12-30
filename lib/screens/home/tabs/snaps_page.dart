import 'dart:async';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/snaps_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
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

  String _timeAgo(int ms) {
    final diff = DateTime.now().millisecondsSinceEpoch - ms;
    final mins = (diff / 60000).floor();
    if (mins < 1) return 'Just now';
    if (mins < 60) return '${mins}m ago';
    final hrs = mins ~/ 60;
    return '${hrs}h ago';
  }

  Future<void> _pickAndCompose(ImageSource source) async {
    final directContacts = widget.contacts
        .where((c) => c['group'] != true && (c['id']?.toString() ?? '').isNotEmpty)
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
      final file = await _picker.pickImage(
        source: source,
        maxWidth: 1080,
        maxHeight: 1920,
        imageQuality: 62,
      );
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
    int durationSeconds = 7;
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
              padding: EdgeInsets.fromLTRB(16, 12, 16, 16 + bottomInset),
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
                      'New Wisp',
                      style: GoogleFonts.josefinSans(
                        fontSize: 18,
                        fontWeight: FontWeight.w700,
                        color: c.textPrimary,
                      ),
                    ),
                    const SizedBox(height: 12),
                    ClipRRect(
                      borderRadius: BorderRadius.circular(18),
                      child: SizedBox(
                        height: 220,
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
                        counterStyle: TextStyle(color: c.textSecondary),
                        hintText: 'Add a quick caption...',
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
                    const SizedBox(height: 6),
                    Row(
                      children: [
                        Icon(
                          Icons.timer_outlined,
                          size: 16,
                          color: c.textSecondary,
                        ),
                        const SizedBox(width: 6),
                        Text(
                          'View timer',
                          style: GoogleFonts.josefinSans(
                            fontSize: 13,
                            color: c.textSecondary,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                        const Spacer(),
                        for (final sec in const [5, 7, 10, 15])
                          Padding(
                            padding: const EdgeInsets.only(left: 6),
                            child: ChoiceChip(
                              visualDensity: VisualDensity.compact,
                              label: Text(
                                '${sec}s',
                                style: GoogleFonts.exo2(
                                  fontSize: 12,
                                  color: durationSeconds == sec
                                      ? c.buttonFg
                                      : c.textSecondary,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                              selected: durationSeconds == sec,
                              selectedColor: c.buttonBg,
                              backgroundColor: c.inputBg,
                              side: BorderSide(color: c.border),
                              onSelected: (_) =>
                                  setSheetState(() => durationSeconds = sec),
                            ),
                          ),
                      ],
                    ),
                    const SizedBox(height: 12),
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
                              width: 60,
                              child: Column(
                                children: [
                                  Container(
                                    padding: const EdgeInsets.all(2.5),
                                    decoration: BoxDecoration(
                                      borderRadius: BorderRadius.circular(16),
                                      border: Border.all(
                                        color: isPicked
                                            ? c.buttonBg
                                            : Colors.transparent,
                                        width: 2.2,
                                      ),
                                    ),
                                    child: Stack(
                                      children: [
                                        UserAvatar(
                                          imageUrl: avatar,
                                          size: 48,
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
                                                size: 12,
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
                      child: ElevatedButton.icon(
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
                                  final ext =
                                      file.name.contains('.')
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
                                    durationSeconds: durationSeconds,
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
                        icon: sending
                            ? SizedBox(
                                width: 16,
                                height: 16,
                                child: CircularProgressIndicator(
                                  strokeWidth: 2,
                                  color: c.buttonFg,
                                ),
                              )
                            : const Icon(Icons.send_rounded, size: 18),
                        label: Text(
                          sending
                              ? 'Sending...'
                              : (selected.isEmpty
                                  ? 'Select friends to send'
                                  : 'Send Wisp (${selected.length})'),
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

    return ListView(
      physics: const BouncingScrollPhysics(
        parent: AlwaysScrollableScrollPhysics(),
      ),
      padding: const EdgeInsets.fromLTRB(14, 14, 14, 100),
      children: [
        // Quick Snap composer card
        Container(
          padding: const EdgeInsets.all(16),
          decoration: BoxDecoration(
            color: c.surface,
            borderRadius: BorderRadius.circular(20),
            border: Border.all(color: c.border.withValues(alpha: 0.85)),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Container(
                    padding: const EdgeInsets.all(8),
                    decoration: BoxDecoration(
                      color: c.buttonBg.withValues(alpha: c.isDark ? 0.25 : 0.14),
                      borderRadius: BorderRadius.circular(12),
                    ),
                    child: Icon(
                      Icons.bolt_rounded,
                      size: 20,
                      color: c.isDark ? Colors.white : kLightAppBar,
                    ),
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'Quick Wisp',
                          style: GoogleFonts.josefinSans(
                            fontSize: 16.5,
                            fontWeight: FontWeight.w700,
                            color: c.textPrimary,
                          ),
                        ),
                        Text(
                          'One-time moments that vanish after opening',
                          style: GoogleFonts.josefinSans(
                            fontSize: 12,
                            color: c.textSecondary,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 14),
              Row(
                children: [
                  Expanded(
                    child: ElevatedButton.icon(
                      style: ElevatedButton.styleFrom(
                        backgroundColor: c.buttonBg,
                        foregroundColor: c.buttonFg,
                        elevation: 0,
                        padding: const EdgeInsets.symmetric(vertical: 12),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(14),
                        ),
                      ),
                      onPressed: () => _pickAndCompose(ImageSource.camera),
                      icon: const Icon(Icons.camera_alt_rounded, size: 18),
                      label: Text(
                        'Camera',
                        style: GoogleFonts.josefinSans(
                          fontSize: 14,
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
                        padding: const EdgeInsets.symmetric(vertical: 12),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(14),
                        ),
                      ),
                      onPressed: () => _pickAndCompose(ImageSource.gallery),
                      icon: const Icon(Icons.photo_library_outlined, size: 18),
                      label: Text(
                        'Gallery',
                        style: GoogleFonts.josefinSans(
                          fontSize: 14,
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
        const SizedBox(height: 18),
        Text(
          'Recent Wisps',
          style: GoogleFonts.josefinSans(
            fontSize: 13.5,
            fontWeight: FontWeight.w700,
            letterSpacing: 0.4,
            color: c.textSecondary,
          ),
        ),
        const SizedBox(height: 10),
        ValueListenableBuilder<List<AeraSnap>>(
          valueListenable: SnapsService.instance.snaps,
          builder: (_, allSnaps, _) {
            return ValueListenableBuilder<Set<String>>(
              valueListenable: SnapsService.instance.openedIds,
              builder: (_, opened, _) {
                final relevant = allSnaps
                    .where((s) =>
                        !s.isExpired &&
                        (s.recipientId == myEmail || s.senderId == myEmail))
                    .toList();

                if (relevant.isEmpty) {
                  return Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 20,
                      vertical: 38,
                    ),
                    decoration: BoxDecoration(
                      color: c.surface.withValues(alpha: 0.65),
                      borderRadius: BorderRadius.circular(18),
                      border: Border.all(
                        color: c.border.withValues(alpha: 0.7),
                      ),
                    ),
                    child: Column(
                      children: [
                        Icon(
                          Icons.camera_outlined,
                          size: 38,
                          color: c.textSecondary.withValues(alpha: 0.65),
                        ),
                        const SizedBox(height: 10),
                        Text(
                          'No Wisps yet',
                          style: GoogleFonts.josefinSans(
                            fontSize: 16,
                            fontWeight: FontWeight.w600,
                            color: c.textPrimary,
                          ),
                        ),
                        const SizedBox(height: 4),
                        Text(
                          'Send a fleeting moment to a friend above',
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
                  children: relevant.map((snap) {
                    final isIncoming = snap.recipientId == myEmail;
                    final isOpened = opened.contains(snap.id);
                    final canOpen = isIncoming ? !isOpened : true;
                    final accentColor = isIncoming
                        ? (isOpened
                            ? c.textSecondary
                            : (c.isDark ? const Color(0xFFFB7185) : const Color(0xFFC2415C)))
                        : (isOpened
                            ? c.textSecondary
                            : (c.isDark ? kAccent : kLightAppBar));

                    final statusLabel = isIncoming
                        ? (isOpened
                            ? 'Opened • ${_timeAgo(snap.createdAtMs)}'
                            : 'Tap to view • ${snap.durationSeconds}s')
                        : (isOpened
                            ? 'Opened • ${_timeAgo(snap.createdAtMs)}'
                            : 'Delivered • ${_timeAgo(snap.createdAtMs)}');

                    final peerName = isIncoming
                        ? snap.senderName
                        : _resolveContactName(snap.recipientId);
                    final peerAvatar = isIncoming
                        ? snap.senderAvatar
                        : _resolveContactAvatar(snap.recipientId);

                    return Container(
                      margin: const EdgeInsets.only(bottom: 10),
                      decoration: BoxDecoration(
                        color: c.surface,
                        borderRadius: BorderRadius.circular(16),
                        border: Border.all(
                          color: (isIncoming && !isOpened)
                              ? accentColor.withValues(alpha: 0.55)
                              : c.border.withValues(alpha: 0.8),
                        ),
                      ),
                      child: ListTile(
                        contentPadding: const EdgeInsets.symmetric(
                          horizontal: 14,
                          vertical: 4,
                        ),
                        leading: Container(
                          padding: const EdgeInsets.all(2),
                          decoration: BoxDecoration(
                            borderRadius: BorderRadius.circular(14),
                            border: Border.all(
                              color: (isIncoming && !isOpened)
                                  ? accentColor
                                  : Colors.transparent,
                              width: 2,
                            ),
                          ),
                          child: UserAvatar(
                            imageUrl: peerAvatar,
                            size: 42,
                            borderRadius: 11,
                          ),
                        ),
                        title: Text(
                          peerName,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: GoogleFonts.josefinSans(
                            fontSize: 15,
                            fontWeight: FontWeight.w700,
                            color: c.textPrimary,
                          ),
                        ),
                        subtitle: Row(
                          children: [
                            Icon(
                              isIncoming
                                  ? (isOpened
                                      ? Icons.check_box_outline_blank_rounded
                                      : Icons.square_rounded)
                                  : (isOpened
                                      ? Icons.send_outlined
                                      : Icons.send_rounded),
                              size: 11,
                              color: accentColor,
                            ),
                            const SizedBox(width: 5),
                            Expanded(
                              child: Text(
                                statusLabel,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: GoogleFonts.exo2(
                                  fontSize: 11.5,
                                  fontWeight: (isIncoming && !isOpened)
                                      ? FontWeight.w600
                                      : FontWeight.w400,
                                  color: accentColor,
                                ),
                              ),
                            ),
                          ],
                        ),
                        trailing: canOpen
                            ? Icon(
                                isIncoming
                                    ? Icons.visibility_rounded
                                    : Icons.chevron_right_rounded,
                                size: 20,
                                color: accentColor,
                              )
                            : null,
                        onTap: canOpen
                            ? () => _openSnapViewer(
                                  snap,
                                  isIncoming: isIncoming,
                                )
                            : null,
                      ),
                    );
                  }).toList(),
                );
              },
            );
          },
        ),
      ],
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

class _SnapViewerPage extends StatefulWidget {
  final AeraSnap snap;

  const _SnapViewerPage({required this.snap});

  @override
  State<_SnapViewerPage> createState() => _SnapViewerPageState();
}

class _SnapViewerPageState extends State<_SnapViewerPage>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller;

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(
      vsync: this,
      duration: Duration(seconds: widget.snap.durationSeconds),
    )
      ..addStatusListener((status) {
        if (status == AnimationStatus.completed && mounted) {
          Navigator.of(context).pop();
        }
      })
      ..forward();
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: GestureDetector(
        onTap: () => Navigator.of(context).pop(),
        child: Stack(
          fit: StackFit.expand,
          children: [
            CachedChatImage(
              imageUrl: widget.snap.imageUrl,
              fit: BoxFit.contain,
            ),
            SafeArea(
              child: Padding(
                padding: const EdgeInsets.fromLTRB(14, 10, 14, 16),
                child: Column(
                  children: [
                    AnimatedBuilder(
                      animation: _controller,
                      builder: (_, _) => ClipRRect(
                        borderRadius: BorderRadius.circular(4),
                        child: LinearProgressIndicator(
                          value: 1.0 - _controller.value,
                          minHeight: 3.5,
                          backgroundColor: Colors.white24,
                          valueColor: const AlwaysStoppedAnimation<Color>(
                            Colors.white,
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(height: 12),
                    Row(
                      children: [
                        UserAvatar(
                          imageUrl: widget.snap.senderAvatar,
                          size: 36,
                          borderRadius: 11,
                        ),
                        const SizedBox(width: 10),
                        Expanded(
                          child: Text(
                            widget.snap.senderName,
                            style: GoogleFonts.josefinSans(
                              color: Colors.white,
                              fontSize: 15.5,
                              fontWeight: FontWeight.w700,
                              shadows: const [
                                Shadow(color: Colors.black54, blurRadius: 8),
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
                    if (widget.snap.caption.isNotEmpty)
                      Container(
                        width: double.infinity,
                        padding: const EdgeInsets.symmetric(
                          horizontal: 16,
                          vertical: 10,
                        ),
                        decoration: BoxDecoration(
                          color: Colors.black.withValues(alpha: 0.58),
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
