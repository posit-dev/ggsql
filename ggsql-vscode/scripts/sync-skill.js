/*
 * Copies the canonical ggsql agent skill into the extension before packaging.
 *
 * The canonical source is the posit-dev/skills repository, fetched over HTTPS
 * at package time. The extension registers the skills/ directory as an agent
 * skill root, so the packaged copy must live inside the extension; this script
 * materialises it at package time rather than keeping a second, hand-maintained
 * copy that would drift.
 */

const fs = require('fs');
const path = require('path');

const source = 'https://raw.githubusercontent.com/posit-dev/skills/main/ggsql/ggsql/SKILL.md';
const destDir = path.join(__dirname, '..', 'skills', 'ggsql');
const dest = path.join(destDir, 'SKILL.md');

async function main() {
    const response = await fetch(source);
    if (!response.ok) {
        console.error(`sync-skill: GET ${source} failed: ${response.status} ${response.statusText}`);
        process.exit(1);
    }
    const content = await response.text();

    // Positron discovers skills by name/description frontmatter; fail loudly if
    // the canonical file ever loses them instead of shipping a broken skill.
    for (const field of ['name:', 'description:']) {
        if (!content.startsWith('---') || !content.includes(`\n${field}`)) {
            console.error(`sync-skill: ${source} is missing '${field}' frontmatter`);
            process.exit(1);
        }
    }

    fs.mkdirSync(destDir, { recursive: true });
    fs.writeFileSync(dest, content);
    console.log(`sync-skill: fetched ${source} -> ${path.relative(process.cwd(), dest)}`);
}

main().catch((err) => {
    console.error(`sync-skill: ${err.message}`);
    process.exit(1);
});
