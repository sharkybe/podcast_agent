// Google Apps Script for the page's anonymous feedback (see docs/hosting.md, "Feedback").
// Paste into a Google Sheet: Extensions > Apps Script. Each message becomes a row in the
// sheet and an email to you from your own Gmail.

const SECRET = 'PASTE THE SAME VALUE AS FEEDBACK_WEBHOOK_SECRET IN RENDER';

function doPost(e) {
  const reply = (o) => ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON);
  let data;
  try { data = JSON.parse(e.postData.contents); } catch (err) { return reply({ ok: false, error: 'bad json' }); }
  if (!SECRET || data.secret !== SECRET) return reply({ ok: false, error: 'wrong secret' });

  const text = String(data.text || '').slice(0, 5000);
  const subject = String(data.subject || 'Anonymous feedback').slice(0, 200);
  // A leading = + - @ would make the sheet treat the text as a formula
  const safe = /^[=+\-@]/.test(text) ? "'" + text : text;
  SpreadsheetApp.getActiveSpreadsheet().getSheets()[0].appendRow([new Date(), safe]);
  MailApp.sendEmail(Session.getEffectiveUser().getEmail(), subject, text);
  return reply({ ok: true });
}
