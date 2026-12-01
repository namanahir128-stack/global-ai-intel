/**
 * Global AI Intel — Dual-Stream Google Drive Archiver (Google Apps Script)
 *
 * Archives BOTH email streams independently into Google Drive:
 *   - Stream A: [Global AI Intel — News & Research] -> "News & Research"
 *   - Stream B: [Global AI Intel — Tools & Workflows] -> "Tools & Workflows"
 *
 * Drive Folder Hierarchy:
 *   Global AI Intel / <YYYY> / <MM> (<Month>) / <Stream Folder> /
 *     - Google Doc edition (readable clean archive)
 *     - Attached raw Markdown (.md) and JSON (.json) files
 *
 * Configuration (ZERO hardcoded secrets, emails, or Drive IDs):
 *   Set optional Script Properties via Project Settings > Script Properties:
 *     - ROOT_FOLDER_ID (optional): Parent Google Drive folder ID; defaults to My Drive root.
 *     - ALERT_EMAIL    (optional): Alert recipient; defaults to Session.getEffectiveUser().getEmail().
 *
 * Setup:
 *   1. Open https://script.google.com and create a project with this script.
 *   2. Run `setupArchiveTrigger()` once and grant Gmail + Drive permissions.
 */

var ARCHIVE_LABEL_NAME = "GlobalIntel-Archived";
var ROOT_FOLDER_NAME = "Global AI Intel";
var GMAIL_QUERY = 'subject:"[Global AI Intel" -label:"' + ARCHIVE_LABEL_NAME + '" newer_than:14d';

var MONTH_NAMES = [
  "January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December"
];

/**
 * Install idempotent time-driven triggers:
 *   - archiveDualStreams(): every 15 minutes
 *   - checkStaleUnarchivedEmails(): every 2 hours (emails [ALERT] if any email sits unarchived > 2h)
 */
function setupArchiveTrigger() {
  var triggers = ScriptApp.getProjectTriggers();
  for (var i = 0; i < triggers.length; i++) {
    var fn = triggers[i].getHandlerFunction();
    if (fn === "archiveDualStreams" || fn === "checkStaleUnarchivedEmails") {
      ScriptApp.deleteTrigger(triggers[i]);
    }
  }
  ScriptApp.newTrigger("archiveDualStreams")
    .timeBased()
    .everyMinutes(15)
    .create();
  ScriptApp.newTrigger("checkStaleUnarchivedEmails")
    .timeBased()
    .everyHours(2)
    .create();
}

/**
 * Health monitor preventing silent Drive archival rot:
 * Emails an [ALERT] if any [Global AI Intel] email older than 2 hours still lacks GlobalIntel-Archived.
 */
function checkStaleUnarchivedEmails() {
  var threads = GmailApp.search(GMAIL_QUERY, 0, 30);
  if (!threads || threads.length === 0) {
    return;
  }

  var twoHoursMs = 2 * 60 * 60 * 1000;
  var nowMs = new Date().getTime();
  var stale = [];

  for (var i = 0; i < threads.length; i++) {
    var thread = threads[i];
    var lastDate = thread.getLastMessageDate();
    if (lastDate && (nowMs - lastDate.getTime()) > twoHoursMs) {
      stale.push(
        thread.getFirstMessageSubject() + " (received " + lastDate.toISOString() + ")"
      );
    }
  }

  if (stale.length > 0) {
    sendFailureAlert_(
      stale,
      "[ALERT] Global AI Intel Drive Archival Stale (>2h unarchived)"
    );
  }
}

/**
 * Main archiver entrypoint: archives News & Research and Tools & Workflows threads cleanly.
 */
function archiveDualStreams() {
  var label = getOrCreateLabel_(ARCHIVE_LABEL_NAME);
  var threads = GmailApp.search(GMAIL_QUERY, 0, 30);
  if (!threads || threads.length === 0) {
    return;
  }

  var failures = [];
  var baseFolder = getOrCreateRootFolder_();

  for (var t = 0; t < threads.length; t++) {
    var thread = threads[t];
    try {
      var messages = thread.getMessages();
      var threadArchived = false;

      for (var m = 0; m < messages.length; m++) {
        var msg = messages[m];
        var subject = msg.getSubject() || "";
        if (subject.indexOf("[Global AI Intel") === -1) {
          continue;
        }
        archiveSingleMessage_(msg, baseFolder);
        threadArchived = true;
      }

      if (threadArchived) {
        thread.addLabel(label);
      }
    } catch (err) {
      failures.push("Thread [" + thread.getFirstMessageSubject() + "]: " + err.message);
    }
  }

  if (failures.length > 0) {
    sendFailureAlert_(failures);
    throw new Error("Drive archival errors: " + failures.join(" | "));
  }
}

/**
 * Archive one email message (attachments + readable Google Doc) into its stream subfolder.
 */
function archiveSingleMessage_(message, baseFolder) {
  var subject = message.getSubject() || "Global AI Intel Briefing";
  var msgDate = message.getDate() || new Date();
  var tz = Session.getScriptTimeZone() || "Asia/Kolkata";

  var yearStr = Utilities.formatDate(msgDate, tz, "yyyy");
  var monthIdx = parseInt(Utilities.formatDate(msgDate, tz, "M"), 10) - 1;
  var monthPrefix = Utilities.formatDate(msgDate, tz, "MM");
  var monthFolderName = monthPrefix + " - " + (MONTH_NAMES[monthIdx] || monthPrefix);

  var streamName = detectStreamFolder_(subject);
  var yearFolder = getOrCreateChildFolder_(baseFolder, yearStr);
  var monthFolder = getOrCreateChildFolder_(yearFolder, monthFolderName);
  var targetFolder = getOrCreateChildFolder_(monthFolder, streamName);

  // Extract Briefing ID or build deterministic title prefix
  var idMatch = subject.match(/\[ID:\s*([^\]]+)\]/);
  var docTitle = idMatch ? idMatch[1] + " — " + streamName : subject.replace(/\[.*?\]\s*/g, "").trim();

  // Save Markdown & JSON attachments without creating duplicate copies
  var attachments = message.getAttachments() || [];
  var markdownBody = "";
  for (var a = 0; a < attachments.length; a++) {
    var att = attachments[a];
    var attName = att.getName();
    if (!fileExistsInFolder_(targetFolder, attName)) {
      targetFolder.createFile(att.copyBlob()).setName(attName);
    }
    if (attName && attName.toLowerCase().slice(-3) === ".md") {
      markdownBody = att.getDataAsString("UTF-8");
    }
  }

  // Create readable Google Doc copy if not yet archived
  if (!fileExistsInFolder_(targetFolder, docTitle)) {
    var bodyText = markdownBody || message.getPlainBody() || subject;
    var doc = DocumentApp.create(docTitle);
    var body = doc.getBody();
    body.clear();
    body.appendParagraph(subject).setHeading(DocumentApp.ParagraphHeading.HEADING1);
    body.appendParagraph(
      "Archived: " + Utilities.formatDate(msgDate, tz, "yyyy-MM-dd HH:mm z")
    ).setHeading(DocumentApp.ParagraphHeading.SUBTITLE);
    body.appendParagraph("");
    appendTextInChunks_(body, bodyText, 8000);
    doc.saveAndClose();

    var docFile = DriveApp.getFileById(doc.getId());
    docFile.moveTo(targetFolder);
  }
}

/**
 * Determine destination stream folder from the subject line.
 */
function detectStreamFolder_(subject) {
  if (subject.indexOf("Tools & Workflows") !== -1 || subject.indexOf("GAI-TOOLS") !== -1) {
    return "Tools & Workflows";
  }
  return "News & Research";
}

/**
 * Split long Markdown payloads into paragraph chunks safe for DocumentApp.
 */
function appendTextInChunks_(body, text, chunkSize) {
  var remaining = text || "";
  while (remaining.length > 0) {
    if (remaining.length <= chunkSize) {
      body.appendParagraph(remaining);
      break;
    }
    var cut = remaining.lastIndexOf("\n", chunkSize);
    if (cut <= 0) {
      cut = chunkSize;
    }
    body.appendParagraph(remaining.substring(0, cut));
    remaining = remaining.substring(cut).replace(/^\n+/, "");
  }
}

function getOrCreateRootFolder_() {
  var props = PropertiesService.getScriptProperties();
  var customParentId = (props.getProperty("ROOT_FOLDER_ID") || "").trim();
  var parent = customParentId ? DriveApp.getFolderById(customParentId) : DriveApp.getRootFolder();
  return getOrCreateChildFolder_(parent, ROOT_FOLDER_NAME);
}

function getOrCreateChildFolder_(parentFolder, name) {
  var existing = parentFolder.getFoldersByName(name);
  if (existing.hasNext()) {
    return existing.next();
  }
  return parentFolder.createFolder(name);
}

function fileExistsInFolder_(folder, fileName) {
  return folder.getFilesByName(fileName).hasNext();
}

function getOrCreateLabel_(name) {
  var label = GmailApp.getUserLabelByName(name);
  return label ? label : GmailApp.createLabel(name);
}

function sendFailureAlert_(failures, customSubject) {
  var props = PropertiesService.getScriptProperties();
  var recipient = (props.getProperty("ALERT_EMAIL") || "").trim();
  if (!recipient) {
    recipient = Session.getEffectiveUser().getEmail();
  }
  if (!recipient) {
    return;
  }
  var body =
    "Global AI Intel Drive Archiver encountered an issue:\n\n" +
    failures.join("\n") +
    "\n\nAffected Gmail threads still lack GlobalIntel-Archived and require attention.";
  MailApp.sendEmail({
    to: recipient,
    subject: customSubject || "[ALERT] Global AI Intel Drive Archival Failed",
    body: body
  });
}
