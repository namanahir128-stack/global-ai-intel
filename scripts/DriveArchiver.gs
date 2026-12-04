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
 *     - GITHUB_PAT     (optional): GitHub fine-grained token (Actions: write) for IST workflow_dispatch scheduling.
 *     - ROOT_FOLDER_ID (optional): Parent Google Drive folder ID; defaults to My Drive root.
 *     - ALERT_EMAIL    (optional): Archiver alert recipient; defaults to Session.getEffectiveUser().getEmail().
 *
 * Setup:
 *   1. Open https://script.google.com and create a project with this script.
 *   2. Add GITHUB_PAT in Script Properties (if using Apps Script IST cron scheduling).
 *   3. Run `setupArchiveTrigger()` once and grant Gmail, Drive & external request permissions.
 */

var ARCHIVE_LABEL_NAME = "GlobalIntel-Archived";
var ROOT_FOLDER_NAME = "Global AI Intel";
var GMAIL_QUERY =
  'subject:"[Global AI Intel" (subject:"News & Research" OR subject:"Tools & Workflows" OR subject:"GAI-") ' +
  '-subject:"[ALERT]" -subject:"Dispatch Failed" -subject:"Drive Archival Stale" ' +
  '-label:"' + ARCHIVE_LABEL_NAME + '" newer_than:14d';

/**
 * Return true for alert/non-briefing subjects so archival & stale-check never touch [ALERT] threads.
 */
function isAlertOrNonBriefingSubject_(subject) {
  var s = (subject || "").trim();
  if (!s) {
    return true;
  }
  if (
    s.indexOf("[ALERT]") !== -1 ||
    s.indexOf("Dispatch Failed") !== -1 ||
    s.indexOf("Drive Archival Stale") !== -1
  ) {
    return true;
  }
  return s.indexOf("[Global AI Intel") === -1;
}

var GITHUB_OWNER = "namanahir128-stack";
var GITHUB_REPO = "global-ai-intel";
var GITHUB_WORKFLOW_FILE = "intel_schedule.yml";

var MONTH_NAMES = [
  "January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December"
];

/**
 * Install idempotent time-driven triggers in Asia/Kolkata timezone:
 *   - archiveDualStreams(): every 15 minutes
 *   - checkStaleUnarchivedEmails(): every 2 hours (alerts if any email sits unarchived > 2h)
 *   - dispatchMorningRun(): daily at ~07:45 AM IST
 *   - dispatchEveningRun(): daily at ~06:45 PM IST
 */
function setupArchiveTrigger() {
  var managed = {
    archiveDualStreams: true,
    checkStaleUnarchivedEmails: true,
    dispatchMorningRun: true,
    dispatchEveningRun: true
  };
  var triggers = ScriptApp.getProjectTriggers();
  for (var i = 0; i < triggers.length; i++) {
    if (managed[triggers[i].getHandlerFunction()]) {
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
  ScriptApp.newTrigger("dispatchMorningRun")
    .timeBased()
    .everyDays(1)
    .atHour(7)
    .nearMinute(45)
    .inTimezone("Asia/Kolkata")
    .create();
  ScriptApp.newTrigger("dispatchEveningRun")
    .timeBased()
    .everyDays(1)
    .atHour(18)
    .nearMinute(45)
    .inTimezone("Asia/Kolkata")
    .create();
}

/**
 * Daily ~07:45 AM IST trigger entrypoint.
 */
function dispatchMorningRun() {
  dispatchGitHubWorkflow_("morning");
}

/**
 * Daily ~06:45 PM IST trigger entrypoint.
 */
function dispatchEveningRun() {
  dispatchGitHubWorkflow_("evening");
}

/**
 * Trigger GitHub Actions workflow_dispatch cleanly on IST schedule with per-day slot lock.
 */
function dispatchGitHubWorkflow_(slot) {
  var props = PropertiesService.getScriptProperties();
  var pat = (props.getProperty("GITHUB_PAT") || "").trim();
  if (!pat) {
    Logger.log("WARN: GITHUB_PAT missing in Script Properties; skipping dispatch for slot=" + slot);
    return;
  }

  var dateIst = Utilities.formatDate(new Date(), "Asia/Kolkata", "yyyy-MM-dd");
  var lockKey = "last_dispatch_" + dateIst + "_" + slot;
  if (props.getProperty(lockKey)) {
    Logger.log("Skipping duplicate workflow_dispatch; already dispatched today: " + lockKey);
    return;
  }

  var url =
    "https://api.github.com/repos/" +
    GITHUB_OWNER +
    "/" +
    GITHUB_REPO +
    "/actions/workflows/" +
    GITHUB_WORKFLOW_FILE +
    "/dispatches";

  var options = {
    method: "post",
    contentType: "application/json",
    headers: {
      Authorization: "Bearer " + pat,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28"
    },
    payload: JSON.stringify({
      ref: "main",
      inputs: {
        slot: slot,
        dry_run: "false"
      }
    }),
    muteHttpExceptions: true
  };

  var statusCode = 0;
  var responseSnippet = "";
  for (var attempt = 1; attempt <= 3; attempt++) {
    statusCode = 0;
    responseSnippet = "";
    try {
      var resp = UrlFetchApp.fetch(url, options);
      statusCode = resp.getResponseCode();
      responseSnippet = (resp.getContentText() || "").substring(0, 400);
    } catch (err) {
      responseSnippet = err && err.message ? err.message : String(err);
    }

    if (statusCode === 204) {
      props.setProperty(lockKey, new Date().toISOString());
      Logger.log(
        "Dispatched GitHub Actions workflow_dispatch cleanly on attempt " +
          attempt +
          ": " +
          lockKey
      );
      return;
    }

    // Stop retrying immediately on permanent client/auth errors
    if (statusCode === 401 || statusCode === 403 || statusCode === 404 || statusCode === 422) {
      Logger.log(
        "Permanent HTTP " +
          statusCode +
          " on attempt " +
          attempt +
          " for " +
          slot +
          "; aborting retries."
      );
      break;
    }

    Logger.log(
      "Transient dispatch failure on attempt " +
        attempt +
        " for " +
        slot +
        " (HTTP " +
        statusCode +
        "): " +
        responseSnippet
    );
    if (attempt === 1) {
      Utilities.sleep(10000);
    } else if (attempt === 2) {
      Utilities.sleep(20000);
    }
  }

  var alertKey = "last_alert_" + dateIst + "_" + slot;
  if (props.getProperty(alertKey)) {
    Logger.log("Skipping duplicate [ALERT] email; already alerted today: " + alertKey);
    return;
  }

  var ownerEmail = (props.getProperty("ALERT_EMAIL") || "").trim();
  if (!ownerEmail) {
    try {
      ownerEmail = (Session.getActiveUser().getEmail() || "").trim();
    } catch (e) {
      ownerEmail = "";
    }
  }
  if (!ownerEmail) {
    ownerEmail = (Session.getEffectiveUser().getEmail() || "").trim();
  }
  if (ownerEmail) {
    MailApp.sendEmail({
      to: ownerEmail,
      subject: "[ALERT] Global AI Intel Dispatch Failed",
      body:
        "GitHub workflow_dispatch failed after up to 3 attempts for slot '" +
        slot +
        "' (" +
        dateIst +
        " IST).\n\nHTTP Status: " +
        statusCode +
        "\nResponse: " +
        responseSnippet
    });
    props.setProperty(alertKey, new Date().toISOString());
  }
}

/**
 * Self-healing catch-up check called inside archiveDualStreams() every 15 minutes:
 *   - Morning catch-up window: 08:05..09:30 IST
 *   - Evening catch-up window: 19:05..20:30 IST
 */
function catchUpMissedDispatch_() {
  var props = PropertiesService.getScriptProperties();
  var now = new Date();
  var dateIst = Utilities.formatDate(now, "Asia/Kolkata", "yyyy-MM-dd");
  var hourIst = parseInt(Utilities.formatDate(now, "Asia/Kolkata", "H"), 10);
  var minIst = parseInt(Utilities.formatDate(now, "Asia/Kolkata", "m"), 10);
  var minutesOfDay = hourIst * 60 + minIst;

  if (minutesOfDay >= 485 && minutesOfDay <= 570) {
    if (!props.getProperty("last_dispatch_" + dateIst + "_morning")) {
      Logger.log("Catch-up dispatching missed morning run (" + dateIst + " IST)");
      dispatchGitHubWorkflow_("morning");
    }
  }

  if (minutesOfDay >= 1145 && minutesOfDay <= 1230) {
    if (!props.getProperty("last_dispatch_" + dateIst + "_evening")) {
      Logger.log("Catch-up dispatching missed evening run (" + dateIst + " IST)");
      dispatchGitHubWorkflow_("evening");
    }
  }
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
    var firstSubj = thread.getFirstMessageSubject() || "";
    if (isAlertOrNonBriefingSubject_(firstSubj)) {
      continue;
    }
    var lastDate = thread.getLastMessageDate();
    if (lastDate && (nowMs - lastDate.getTime()) > twoHoursMs) {
      stale.push(
        firstSubj + " (received " + lastDate.toISOString() + ")"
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
 * Main archiver entrypoint: archives News & Research and Tools & Workflows threads cleanly,
 * then runs self-healing dispatch catch-up inside an isolated try/catch.
 */
function archiveDualStreams() {
  var failures = [];
  try {
    var label = getOrCreateLabel_(ARCHIVE_LABEL_NAME);
    var threads = GmailApp.search(GMAIL_QUERY, 0, 30);
    if (threads && threads.length > 0) {
      var baseFolder = getOrCreateRootFolder_();

      for (var t = 0; t < threads.length; t++) {
        var thread = threads[t];
        var firstSubject = thread.getFirstMessageSubject() || "";
        if (isAlertOrNonBriefingSubject_(firstSubject)) {
          continue;
        }
        try {
          var messages = thread.getMessages();
          var threadArchived = false;

          for (var m = 0; m < messages.length; m++) {
            var msg = messages[m];
            var subject = msg.getSubject() || "";
            if (isAlertOrNonBriefingSubject_(subject)) {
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
  } finally {
    try {
      catchUpMissedDispatch_();
    } catch (catchErr) {
      Logger.log(
        "WARN: catchUpMissedDispatch_ failed: " +
          (catchErr && catchErr.message ? catchErr.message : String(catchErr))
      );
    }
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
