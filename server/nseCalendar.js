'use strict';

const fs = require('fs');
const path = require('path');

const HOLIDAYS_FILE = path.join(__dirname, '..', 'engine', 'nse_holidays.json');
const IST_OFFSET_MS = 5.5 * 60 * 60 * 1000;
const holidayMap = JSON.parse(fs.readFileSync(HOLIDAYS_FILE, 'utf8')).holidays;

function toIstParts(nowMs = Date.now()) {
  const ist = new Date(nowMs + IST_OFFSET_MS);
  return {
    dateKey: ist.toISOString().slice(0, 10),
    dayOfWeek: ist.getUTCDay(),
    minutesOfDay: ist.getUTCHours() * 60 + ist.getUTCMinutes(),
  };
}

function getHolidayName(value = Date.now()) {
  const key = typeof value === 'string' ? value.slice(0, 10) : toIstParts(value).dateKey;
  return holidayMap[key] || null;
}

function isNseHoliday(value = Date.now()) {
  return Boolean(getHolidayName(value));
}

function isNseTradingDay(nowMs = Date.now()) {
  const { dateKey, dayOfWeek } = toIstParts(nowMs);
  return dayOfWeek !== 0 && dayOfWeek !== 6 && !holidayMap[dateKey];
}

function isNseMarketOpen(nowMs = Date.now()) {
  if (!isNseTradingDay(nowMs)) return false;
  const { minutesOfDay } = toIstParts(nowMs);
  return minutesOfDay >= 555 && minutesOfDay <= 930;
}

// 09:00–09:15 IST is the pre-open session: no new positions may be taken.
function isPreOpenWindow(nowMs = Date.now()) {
  const { minutesOfDay } = toIstParts(nowMs);
  return minutesOfDay >= 540 && minutesOfDay < 555;
}

function getCalendarStatus(nowMs = Date.now()) {
  const { dateKey, dayOfWeek } = toIstParts(nowMs);
  const holidayName = holidayMap[dateKey] || null;
  const isWeekend = dayOfWeek === 0 || dayOfWeek === 6;
  const isTradingDay = !isWeekend && !holidayName;
  return {
    dateIst: dateKey,
    isWeekend,
    isHoliday: Boolean(holidayName),
    holidayName,
    isTradingDay,
    isMarketOpen: isTradingDay && isNseMarketOpen(nowMs),
    holidayCount: Object.keys(holidayMap).length,
  };
}

module.exports = { getHolidayName, isNseHoliday, isNseTradingDay, isNseMarketOpen, isPreOpenWindow, getCalendarStatus };
