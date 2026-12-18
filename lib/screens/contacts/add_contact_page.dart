import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/screens/contacts/create_group_page.dart';
import 'package:aera/widgets/loading_dialog.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:lottie/lottie.dart';

class AddContactPage extends StatefulWidget {
  const AddContactPage({super.key});

  @override
  State<AddContactPage> createState() => _AddContactPageState();
}

class _AddContactPageState extends State<AddContactPage> {
  final TextEditingController _searchController = TextEditingController();
  Map<String, dynamic> _result = {'count': null, 'users': <dynamic>[]};

  @override
  void initState() {
    super.initState();
    _fetchAllUsers();
  }

  @override
  void dispose() {
    _searchController.dispose();
    super.dispose();
  }

  List<dynamic> _filterOutSelf(List<dynamic> users) {
    final myEmail = AuthService.instance.currentEmail;
    if (myEmail == null) return users;
    return users
        .where((u) => u is Map && u['user_id']?.toString() != myEmail)
        .toList();
  }

  Future<void> _fetchAllUsers() async {
    final data = await chatApi.getAllUsers();
    final filtered = _filterOutSelf((data['users'] as List?) ?? []);
    if (!mounted) return;
    setState(() {
      _result = {'count': filtered.length, 'users': filtered};
    });
  }

  Future<void> _filterList(String query) async {
    final users = await chatApi.searchUsers(query.toLowerCase().trim());
    final filtered = _filterOutSelf(users);
    if (!mounted) return;
    setState(() {
      _result = {'count': filtered.length, 'users': filtered};
    });
  }

  Future<void> _refreshContacts() async {
    final email = AuthService.instance.currentEmail;
    if (email == null) return;
    final data = await chatApi.getUserContacts(email);
    AppState.instance.updateContacts(data);
  }

  Future<void> _addUserContact(Map<String, dynamic> user) async {
    final email = AuthService.instance.currentEmail;
    final targetId = user['user_id']?.toString();
    if (email == null || targetId == null) return;

    showLoadingDialog(context, 'Adding contact…');
    String status = 'contact_added';
    try {
      final res = await chatApi.addContact(email, targetId);
      status = res['status']?.toString() ?? 'contact_added';
      await _refreshContacts();
    } finally {
      if (mounted) {
        Navigator.pop(context); // close loading dialog
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
              status == 'already_exists'
                  ? 'Contact already in your list'
                  : 'Contact added',
            ),
            duration: const Duration(seconds: 1),
          ),
        );
        Navigator.pop(context); // return to home
      }
    }
  }

  void _showJoinGroupDialog() {
    final codeController = TextEditingController();

    showDialog<void>(
      context: context,
      builder: (dialogContext) => Dialog(
        backgroundColor: Colors.transparent,
        child: Container(
          decoration: BoxDecoration(
            image: const DecorationImage(
              image: AssetImage('assets/images/interstellar.jpg'),
              fit: BoxFit.cover,
            ),
            color: kSurface,
            borderRadius: BorderRadius.circular(24),
            border: Border.all(color: kInputBorder),
          ),
          height: 185,
          padding: const EdgeInsets.all(15),
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              TextField(
                style: GoogleFonts.josefinSans(color: Colors.white),
                controller: codeController,
                cursorColor: kAccent,
                decoration: InputDecoration(
                  prefixIcon: const Icon(
                    Icons.label_important_outlined,
                    size: 22,
                    color: kTextPrimary,
                  ),
                  hintText: 'Enter Group Code...',
                  hintStyle: GoogleFonts.josefinSans(
                    letterSpacing: 1.5,
                    color: Colors.white70,
                  ),
                  fillColor: kDivider,
                  filled: true,
                  enabledBorder: OutlineInputBorder(
                    borderSide: const BorderSide(color: kInputBorder),
                    borderRadius: BorderRadius.circular(16),
                  ),
                  focusedBorder: OutlineInputBorder(
                    borderSide: const BorderSide(color: kPrimaryVariant),
                    borderRadius: BorderRadius.circular(16),
                  ),
                ),
              ),
              const SizedBox(height: 15),
              ElevatedButton(
                style: ElevatedButton.styleFrom(
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(14),
                  ),
                  elevation: 10,
                  backgroundColor: kPrimaryVariant,
                ),
                onPressed: () async {
                  HapticFeedback.heavyImpact();
                  final code = codeController.text.trim();
                  final userId = AuthService.instance.currentEmail;
                  if (code.isEmpty || userId == null) return;

                  showLoadingDialog(dialogContext, 'Joining Group...');
                  try {
                    await chatApi.addMemberToGroup(userId, code);
                    await _refreshContacts();
                  } finally {
                    if (dialogContext.mounted) {
                      Navigator.pop(dialogContext); // close loading
                      Navigator.pop(dialogContext); // close join dialog
                    }
                    if (mounted) {
                      ScaffoldMessenger.of(context).showSnackBar(
                        const SnackBar(
                          content: Text('Joined group'),
                          duration: Duration(seconds: 1),
                        ),
                      );
                      Navigator.pop(context); // return to home
                    }
                  }
                },
                child: Text(
                  'Join Group',
                  style: GoogleFonts.josefinSans(
                    color: kTextPrimary,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    ).then((_) => codeController.dispose());
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final count = _result['count'] as int?;
    final users = (_result['users'] as List?) ?? [];

    return Scaffold(
      appBar: AppBar(
        backgroundColor: c.appBar,
        leading: IconButton(
          onPressed: () => Navigator.pop(context),
          icon: const Icon(Icons.arrow_back_ios_new_rounded),
        ),
        centerTitle: true,
        title: Text(
          'Add Contacts',
          style: GoogleFonts.josefinSans(letterSpacing: 2),
        ),
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.only(top: 10, bottom: 20),
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 10),
              child: SizedBox(
                height: 50,
                child: TextField(
                  controller: _searchController,
                  onChanged: _filterList,
                  cursorColor: kAccent,
                  style: GoogleFonts.josefinSans(color: c.textPrimary),
                  decoration: InputDecoration(
                    prefixIcon: const Icon(Icons.search, size: 22),
                    suffixIcon: _searchController.text.isNotEmpty
                        ? IconButton(
                            icon: const Icon(Icons.close_rounded, size: 18),
                            onPressed: () {
                              _searchController.clear();
                              _fetchAllUsers();
                            },
                          )
                        : null,
                    hintText: 'Find a star to chat with.....',
                    hintStyle: GoogleFonts.josefinSans(
                      letterSpacing: 1.4,
                      color: c.textSecondary,
                    ),
                    fillColor: c.searchFill,
                    filled: true,
                    enabledBorder: OutlineInputBorder(
                      borderSide: BorderSide(color: c.border),
                      borderRadius: BorderRadius.circular(18),
                    ),
                    focusedBorder: OutlineInputBorder(
                      borderSide: const BorderSide(color: kPrimaryVariant),
                      borderRadius: BorderRadius.circular(18),
                    ),
                  ),
                ),
              ),
            ),
            const SizedBox(height: 10),
            _ActionCard(
              icon: Icons.group_add_outlined,
              label: 'Create a Group',
              onTap: () {
                Navigator.push(
                  context,
                  MaterialPageRoute(builder: (_) => const CreateGroupPage()),
                );
              },
            ),
            _ActionCard(
              icon: Icons.vpn_key_outlined,
              label: 'Join a Group via Code',
              onTap: _showJoinGroupDialog,
            ),
            const SizedBox(height: 6),
            if (count == null) ...[
              const SizedBox(height: 100),
              LottieBuilder.asset('assets/lotties/hello.json'),
            ] else if (count == 0) ...[
              const SizedBox(height: 140),
              LottieBuilder.asset('assets/lotties/loader_cat.json'),
            ] else
              ListView.builder(
                shrinkWrap: true,
                physics: const NeverScrollableScrollPhysics(),
                itemCount: users.length,
                itemBuilder: (_, index) {
                  final user = Map<String, dynamic>.from(users[index] as Map);
                  final pic = user['profile_pic']?.toString() ??
                      AppConstants.defaultAvatarUrl;
                  final name = user['name']?.toString() ?? 'User';
                  final uid = user['user_id']?.toString() ?? '';
                  final alreadyAdded =
                      AppState.instance.findContactById(uid) != null;

                  return Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 8,
                      vertical: 4,
                    ),
                    child: Material(
                      color: c.cardColor,
                      borderRadius: BorderRadius.circular(15),
                      child: InkWell(
                        borderRadius: BorderRadius.circular(15),
                        splashColor: kAccent.withValues(alpha: 0.14),
                        highlightColor: kPrimaryVariant.withValues(alpha: 0.16),
                        onTap: () => _addUserContact(user),
                        child: Container(
                          decoration: BoxDecoration(
                            borderRadius: BorderRadius.circular(15),
                            border: Border.all(
                              color: c.border.withValues(alpha: 0.6),
                            ),
                          ),
                          width: double.infinity,
                          height: 62,
                          padding: const EdgeInsets.symmetric(horizontal: 10),
                        child: Row(
                          children: [
                            UserAvatar(
                              imageUrl: pic,
                              size: 44,
                              borderRadius: 12,
                            ),
                            const SizedBox(width: 12),
                            Expanded(
                              child: Column(
                                mainAxisAlignment: MainAxisAlignment.center,
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Text(
                                    name,
                                    overflow: TextOverflow.ellipsis,
                                    style: GoogleFonts.josefinSans(
                                      fontWeight: FontWeight.w600,
                                      fontSize: 15,
                                    ),
                                  ),
                                  Text(
                                    uid,
                                    overflow: TextOverflow.ellipsis,
                                    style: GoogleFonts.josefinSans(
                                      color: kTextSecondary,
                                      fontSize: 12,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                            Icon(
                              alreadyAdded
                                  ? Icons.check_circle_outline_rounded
                                  : Icons.person_add_alt_1_rounded,
                              size: 20,
                              color: alreadyAdded ? kTextSecondary : kIcon,
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                  );
                },
              ),
          ],
        ),
      ),
    );
  }
}

class _ActionCard extends StatelessWidget {
  final IconData icon;
  final String label;
  final VoidCallback onTap;

  const _ActionCard({
    required this.icon,
    required this.label,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
      child: InkWell(
        borderRadius: BorderRadius.circular(15),
        onTap: onTap,
        child: Container(
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(15),
            color: c.surface,
            border: Border.all(color: c.border),
          ),
          height: 52,
          child: Row(
            children: [
              Padding(
                padding: const EdgeInsets.all(6.0),
                child: Container(
                  height: 38,
                  width: 38,
                  decoration: BoxDecoration(
                    borderRadius: BorderRadius.circular(12),
                    color: kPrimaryVariant,
                  ),
                  child: Icon(icon, color: Colors.white, size: 20),
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: Text(
                  label,
                  style: GoogleFonts.josefinSans(
                    fontSize: 16,
                    fontWeight: FontWeight.w500,
                    color: c.textPrimary,
                  ),
                ),
              ),
              Padding(
                padding: const EdgeInsets.only(right: 12),
                child: Icon(
                  Icons.chevron_right_rounded,
                  color: c.textSecondary,
                  size: 20,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
