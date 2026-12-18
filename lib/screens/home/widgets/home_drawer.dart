import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/media_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/screens/auth/login_page.dart';
import 'package:aera/screens/settings/settings_page.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

class HomeDrawer extends StatefulWidget {
  final VoidCallback toggleTheme;

  const HomeDrawer({super.key, required this.toggleTheme});

  @override
  State<HomeDrawer> createState() => _HomeDrawerState();
}

class _HomeDrawerState extends State<HomeDrawer> {
  late final TextEditingController _nameController;
  bool _readOnly = true;
  bool _isUploading = false;

  @override
  void initState() {
    super.initState();
    _nameController = TextEditingController(
      text: AuthService.instance.currentDisplayName,
    );
  }

  @override
  void dispose() {
    _nameController.dispose();
    super.dispose();
  }

  Future<void> _pickAndUploadAvatar() async {
    final user = AuthService.instance.currentUser;
    final email = user?.email;
    if (user == null || email == null) return;

    HapticFeedback.selectionClick();
    final image = await MediaService.instance.pickImageFromGallery();
    if (image == null) return;

    setState(() => _isUploading = true);
    try {
      final url = await MediaService.instance.uploadImageFile(image);
      await user.updatePhotoURL(url);
      await chatApi.updateUserProfilePic(email, url);
    } finally {
      if (mounted) setState(() => _isUploading = false);
    }
  }

  Future<void> _saveDisplayName() async {
    final user = AuthService.instance.currentUser;
    final email = user?.email;
    if (user == null || email == null) return;

    final newName = _nameController.text.trim();
    if (newName.isEmpty) return;

    setState(() => _readOnly = true);
    await SyncQueueService.instance.enqueueUpdateProfile(
      email: email,
      name: newName,
    );
  }

  Future<void> _logout() async {
    await chatApi.setOffline();
    await AuthService.instance.signOut();
    AppState.instance.clearUserSessionCache();
    if (!mounted) return;
    Navigator.pushReplacement(
      context,
      MaterialPageRoute(
        builder: (_) => LoginPage(toggleTheme: widget.toggleTheme),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final photoUrl = AuthService.instance.currentPhotoUrl;

    return SafeArea(
      child: Drawer(
        backgroundColor: c.surface,
        width: 300,
        child: Column(
          children: [
            const SizedBox(height: 20),
            SizedBox(
              height: 100,
              child: Stack(
                children: [
                  Align(
                    alignment: Alignment.center,
                    child: UserAvatar(
                      imageUrl: photoUrl,
                      size: 96,
                      borderRadius: 20,
                    ),
                  ),
                  Padding(
                    padding: const EdgeInsets.all(8.0),
                    child: Align(
                      alignment: Alignment.centerRight,
                      child: ElevatedButton(
                        onPressed: _isUploading ? null : _pickAndUploadAvatar,
                        style: ElevatedButton.styleFrom(
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(15),
                          ),
                          backgroundColor: kPrimaryVariant,
                          elevation: 5,
                        ),
                        child: _isUploading
                            ? const SizedBox(
                                height: 20,
                                width: 20,
                                child: CircularProgressIndicator(
                                  color: Colors.white,
                                  strokeWidth: 1.5,
                                ),
                              )
                            : const Icon(
                                Icons.edit,
                                size: 22,
                                color: Colors.white,
                              ),
                      ),
                    ),
                  ),
                ],
              ),
            ),
            Padding(
              padding: const EdgeInsets.all(8.0),
              child: Row(
                children: [
                  Expanded(
                    child: Container(
                      height: 50,
                      decoration: BoxDecoration(
                        borderRadius: BorderRadius.circular(16),
                        color: c.inputBg,
                        border: Border.all(color: c.border),
                      ),
                      child: Center(
                        child: TextField(
                          controller: _nameController,
                          style: GoogleFonts.josefinSans(color: c.textPrimary),
                          cursorColor: kAccent,
                          maxLines: 1,
                          readOnly: _readOnly,
                          decoration: InputDecoration(
                            isDense: true,
                            prefixIcon: IconButton(
                              onPressed: () {
                                setState(() => _readOnly = !_readOnly);
                              },
                              icon: Icon(
                                Icons.mode_edit_outline_outlined,
                                color: c.textSecondary,
                              ),
                            ),
                            border: InputBorder.none,
                          ),
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  ElevatedButton(
                    style: ElevatedButton.styleFrom(
                      elevation: 5,
                      backgroundColor: kPrimaryVariant,
                      minimumSize: const Size(48, 48),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(15),
                      ),
                    ),
                    onPressed: _saveDisplayName,
                    child: const Icon(
                      Icons.task_alt,
                      color: Color.fromARGB(255, 82, 255, 160),
                      size: 20,
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 12),
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 12),
              child: Builder(
                builder: (ctx) {
                  final c = AppThemeColors.of(ctx);
                  return ListTile(
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(14),
                    ),
                    tileColor: c.surface,
                    leading: Icon(Icons.settings_outlined, color: c.textPrimary),
                    title: Text(
                      'Settings',
                      style: GoogleFonts.josefinSans(
                        fontWeight: FontWeight.w600,
                        color: c.textPrimary,
                      ),
                    ),
                    trailing: Icon(
                      Icons.chevron_right_rounded,
                      color: c.textSecondary,
                    ),
                    onTap: () {
                      Navigator.pop(context);
                      Navigator.push(
                        context,
                        MaterialPageRoute(
                          builder: (_) =>
                              SettingsPage(toggleTheme: widget.toggleTheme),
                        ),
                      );
                    },
                  );
                },
              ),
            ),
            const SizedBox(height: 12),
            ElevatedButton(
              style: ElevatedButton.styleFrom(
                elevation: 10,
                backgroundColor: const Color.fromARGB(148, 192, 228, 255),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(15),
                ),
              ),
              onPressed: _logout,
              child: Text(
                'Logout !',
                style: GoogleFonts.josefinSans(
                  fontWeight: FontWeight.w600,
                  color: const Color.fromARGB(215, 248, 3, 3),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
