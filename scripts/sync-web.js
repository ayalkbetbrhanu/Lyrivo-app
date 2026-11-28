const fs = require('fs');
const path = require('path');

const srcDir = path.join(__dirname, '..', 'frontend');
const destDir = path.join(__dirname, '..', 'www');

fs.rmSync(destDir, { recursive: true, force: true });
fs.cpSync(srcDir, destDir, { recursive: true });
console.log('Synced frontend/ to www/ successfully!');
