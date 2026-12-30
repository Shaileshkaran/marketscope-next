const crypto = require('crypto');
const db = require('./db');
const { CONFIG, getPlan, getPlanAmountPaise } = require('./config');
const {
  generateId,
  computeRazorpaySignature,
  verifyRazorpaySignature,
  verifyRazorpayWebhookSignature,
} = require('./security');

function getRazorpayStatus() {
  return {
    liveConfigured: CONFIG.razorpayLiveConfigured,
    mode: CONFIG.razorpayLiveConfigured ? 'live' : (CONFIG.razorpaySandboxFallback ? 'sandbox' : 'disabled'),
    keyId: CONFIG.razorpayLiveConfigured ? CONFIG.razorpayKeyId : 'rzp_test_sandbox_local',
    webhookConfigured: Boolean(CONFIG.razorpayWebhookSecret),
  };
}

function activateSubscription({ userId, planId, billingCycle, razorpayOrderId = null, razorpayPaymentId = null, provider = 'razorpay', amountPaise = 0 }) {
  const now = new Date();
  const days = billingCycle === 'yearly' ? 365 : 30;
  const end = new Date(now.getTime() + days * 24 * 60 * 60 * 1000);
  const existing = db.get('SELECT id FROM subscriptions WHERE user_id = ?', [userId]);

  if (existing) {
    db.run(
      `UPDATE subscriptions
       SET plan_id = ?, billing_cycle = ?, status = 'active',
           current_period_start = ?, current_period_end = ?,
           razorpay_order_id = ?, razorpay_payment_id = ?, updated_at = ?
       WHERE user_id = ?`,
      [planId, billingCycle, now.toISOString(), end.toISOString(), razorpayOrderId, razorpayPaymentId, now.toISOString(), userId]
    );
  } else {
    db.run(
      `INSERT INTO subscriptions (id, user_id, plan_id, billing_cycle, status, current_period_start, current_period_end, razorpay_order_id, razorpay_payment_id, updated_at)
       VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?, ?)`,
      [generateId('sub'), userId, planId, billingCycle, now.toISOString(), end.toISOString(), razorpayOrderId, razorpayPaymentId, now.toISOString()]
    );
  }

  return {
    planId,
    billingCycle,
    status: 'active',
    provider,
    amountPaise,
    currentPeriodStart: now.toISOString(),
    currentPeriodEnd: end.toISOString(),
  };
}

async function createCheckoutOrder({ user, planId, billingCycle = 'monthly' }) {
  const cleanCycle = billingCycle === 'yearly' ? 'yearly' : 'monthly';
  if (planId === 'autotrade') {
    throw new Error('Live trading is restricted to the owner account. Choose the Pro plan for full analytics and paper automation.');
  }
  if (planId !== 'pro') {
    throw new Error('Select the Pro plan to create a Razorpay order.');
  }

  const plan = getPlan(planId);
  const amountPaise = getPlanAmountPaise(planId, cleanCycle);
  if (amountPaise <= 0) {
    throw new Error('Invalid plan amount.');
  }

  const receipt = `ms_${user.id.slice(-6)}_${Date.now().toString(36)}`;
  const now = new Date().toISOString();

  if (CONFIG.razorpayLiveConfigured) {
    const basicAuth = Buffer.from(`${CONFIG.razorpayKeyId}:${CONFIG.razorpayKeySecret}`, 'utf8').toString('base64');
    const resp = await fetch('https://api.razorpay.com/v1/orders', {
      method: 'POST',
      headers: {
        Authorization: `Basic ${basicAuth}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        amount: amountPaise,
        currency: 'INR',
        receipt,
        notes: {
          userId: user.id,
          userEmail: user.email,
          planId: plan.id,
          billingCycle: cleanCycle,
        },
      }),
    });

    const data = await resp.json().catch(() => ({}));
    if (!resp.ok || !data.id) {
      const desc = data?.error?.description || `Razorpay API HTTP ${resp.status}`;
      throw new Error(`Could not create Razorpay order: ${desc}`);
    }

    const paymentRowId = generateId('pay');
    db.run(
      `INSERT INTO payments (id, user_id, plan_id, billing_cycle, amount_paise, currency, provider, razorpay_order_id, status, raw_meta, created_at)
       VALUES (?, ?, ?, ?, ?, 'INR', 'razorpay', ?, 'created', ?, ?)`,
      [paymentRowId, user.id, plan.id, cleanCycle, amountPaise, data.id, JSON.stringify({ receipt }), now]
    );

    return {
      mode: 'live',
      keyId: CONFIG.razorpayKeyId,
      orderId: data.id,
      amount: amountPaise,
      currency: 'INR',
      planId: plan.id,
      planName: plan.name,
      billingCycle: cleanCycle,
      receipt,
      prefill: {
        name: user.name,
        email: user.email,
      },
    };
  }

  if (!CONFIG.razorpaySandboxFallback) {
    throw new Error('Razorpay is not configured on this server. Set RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET in .env.');
  }

  // Sandbox/test order signed locally so desktop end-to-end checkout testing works without live keys
  const orderId = `order_sandbox_${crypto.randomBytes(6).toString('hex')}`;
  const paymentRowId = generateId('pay');
  db.run(
    `INSERT INTO payments (id, user_id, plan_id, billing_cycle, amount_paise, currency, provider, razorpay_order_id, status, raw_meta, created_at)
     VALUES (?, ?, ?, ?, ?, 'INR', 'razorpay_test', ?, 'created', ?, ?)`,
    [paymentRowId, user.id, plan.id, cleanCycle, amountPaise, orderId, JSON.stringify({ receipt, sandbox: true }), now]
  );

  return {
    mode: 'sandbox',
    keyId: 'rzp_test_sandbox_local',
    orderId,
    amount: amountPaise,
    currency: 'INR',
    planId: plan.id,
    planName: plan.name,
    billingCycle: cleanCycle,
    receipt,
    prefill: {
      name: user.name,
      email: user.email,
    },
  };
}

function verifyAndActivatePayment({ user, orderId, paymentId, signature, isSandboxConfirm = false }) {
  const payment = db.get(
    'SELECT * FROM payments WHERE razorpay_order_id = ? AND user_id = ?',
    [orderId, user.id]
  );
  if (!payment) {
    throw new Error('Order not found for your account.');
  }

  if (payment.status === 'paid') {
    const sub = db.get('SELECT * FROM subscriptions WHERE user_id = ?', [user.id]);
    return {
      alreadyPaid: true,
      subscription: sub,
      paymentId: payment.razorpay_payment_id,
    };
  }

  if (payment.provider === 'razorpay') {
    if (!CONFIG.razorpayLiveConfigured) {
      throw new Error('Razorpay live secret missing; cannot verify live payment.');
    }
    const ok = verifyRazorpaySignature(orderId, paymentId, signature, CONFIG.razorpayKeySecret);
    if (!ok) {
      db.run('UPDATE payments SET status = ? WHERE id = ?', ['failed', payment.id]);
      throw new Error('Invalid Razorpay payment signature.');
    }
  } else if (payment.provider === 'razorpay_test') {
    if (!CONFIG.razorpaySandboxFallback) {
      throw new Error('Sandbox checkout is disabled.');
    }
    if (!isSandboxConfirm) {
      const ok = verifyRazorpaySignature(orderId, paymentId, signature, CONFIG.sessionSecret);
      if (!ok) {
        throw new Error('Invalid sandbox payment signature.');
      }
    }
  } else {
    throw new Error(`Unsupported payment provider: ${payment.provider}`);
  }

  const finalPaymentId = paymentId || `pay_sandbox_${crypto.randomBytes(6).toString('hex')}`;
  const now = new Date().toISOString();

  const activated = db.transaction(() => {
    db.run(
      `UPDATE payments
       SET status = 'paid', razorpay_payment_id = ?, paid_at = ?
       WHERE id = ?`,
      [finalPaymentId, now, payment.id]
    );
    return activateSubscription({
      userId: user.id,
      planId: payment.plan_id,
      billingCycle: payment.billing_cycle,
      razorpayOrderId: orderId,
      razorpayPaymentId: finalPaymentId,
      provider: payment.provider,
      amountPaise: payment.amount_paise,
    });
  });

  return {
    alreadyPaid: false,
    paymentId: finalPaymentId,
    provider: payment.provider,
    subscription: activated,
  };
}

function handleRazorpayWebhook(rawBody, signatureHeader) {
  if (!CONFIG.razorpayWebhookSecret) {
    return { handled: false, reason: 'Webhook secret not configured.' };
  }
  const ok = verifyRazorpayWebhookSignature(rawBody, signatureHeader, CONFIG.razorpayWebhookSecret);
  if (!ok) {
    const err = new Error('Invalid Razorpay webhook signature.');
    err.statusCode = 400;
    throw err;
  }

  const event = JSON.parse(rawBody.toString('utf8'));
  const eventType = event.event || '';
  if (eventType === 'payment.captured' || eventType === 'order.paid') {
    const entity = event?.payload?.payment?.entity || event?.payload?.order?.entity || {};
    const orderId = entity.order_id || entity.id;
    const paymentId = event?.payload?.payment?.entity?.id || null;
    if (orderId) {
      const payment = db.get('SELECT * FROM payments WHERE razorpay_order_id = ?', [orderId]);
      if (payment && payment.status !== 'paid') {
        const now = new Date().toISOString();
        db.transaction(() => {
          db.run(
            `UPDATE payments SET status = 'paid', razorpay_payment_id = ?, paid_at = ? WHERE id = ?`,
            [paymentId || payment.razorpay_payment_id, now, payment.id]
          );
          activateSubscription({
            userId: payment.user_id,
            planId: payment.plan_id,
            billingCycle: payment.billing_cycle,
            razorpayOrderId: orderId,
            razorpayPaymentId: paymentId,
            provider: 'razorpay',
            amountPaise: payment.amount_paise,
          });
        });
        return { handled: true, eventType, orderId };
      }
    }
  } else if (eventType === 'payment.failed') {
    const orderId = event?.payload?.payment?.entity?.order_id;
    if (orderId) {
      db.run(
        `UPDATE payments SET status = 'failed' WHERE razorpay_order_id = ? AND status = 'created'`,
        [orderId]
      );
    }
  }
  return { handled: true, eventType };
}

function generateSandboxSignature(orderId, paymentId) {
  return computeRazorpaySignature(orderId, paymentId, CONFIG.sessionSecret);
}

function listUserPayments(userId, limit = 25) {
  return db.all(
    `SELECT id, plan_id, billing_cycle, amount_paise, currency, provider, razorpay_order_id, razorpay_payment_id, status, created_at, paid_at
     FROM payments
     WHERE user_id = ?
     ORDER BY created_at DESC
     LIMIT ?`,
    [userId, limit]
  );
}

module.exports = {
  getRazorpayStatus,
  activateSubscription,
  createCheckoutOrder,
  verifyAndActivatePayment,
  handleRazorpayWebhook,
  generateSandboxSignature,
  listUserPayments,
};
